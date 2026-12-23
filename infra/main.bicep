// PolicyGround infrastructure (Phase 1).
// Deploy:   az deployment group create -g <rg> -f infra/main.bicep -p prefix=pgdev
// Preview:  az deployment group what-if -g <rg> -f infra/main.bicep -p prefix=pgdev
// Not yet validated against a live subscription: run what-if first and check model
// names/versions and regional availability. Set a budget alert on the resource group.

@description('Short lowercase prefix for resource names')
param prefix string = 'pgdev'
param location string = resourceGroup().location

@description('Azure AI Search tier. free is enough for development if available; basic for semantic ranking at scale.')
@allowed(['free', 'basic', 'standard'])
param searchSku string = 'basic'

param chatModel string = 'gpt-4.1-mini'
param chatModelVersion string = '2025-04-14'
param embeddingModel string = 'text-embedding-3-small'
param embeddingModelVersion string = '1'

@description('Container image; replaced by CI after the first push to the registry')
param image string = 'mcr.microsoft.com/azuredocs/containerapps-helloworld:latest'

var suffix = uniqueString(resourceGroup().id)

// ---------- Observability ----------
resource logs 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${prefix}-logs-${suffix}'
  location: location
  properties: { sku: { name: 'PerGB2018' }, retentionInDays: 30 }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${prefix}-ai-${suffix}'
  location: location
  kind: 'web'
  properties: { Application_Type: 'web', WorkspaceResourceId: logs.id }
}

// ---------- Secrets ----------
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: take('${prefix}kv${suffix}', 24)
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
  }
}

// ---------- Models ----------
resource openai 'Microsoft.CognitiveServices/accounts@2023-05-01' = {
  name: '${prefix}-aoai-${suffix}'
  location: location
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-aoai-${suffix}'
    disableLocalAuth: true // Entra ID only, no API keys
  }
}

resource chatDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openai
  name: chatModel
  sku: { name: 'GlobalStandard', capacity: 30 }
  properties: { model: { format: 'OpenAI', name: chatModel, version: chatModelVersion } }
}

resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openai
  name: embeddingModel
  sku: { name: 'Standard', capacity: 30 }
  properties: { model: { format: 'OpenAI', name: embeddingModel, version: embeddingModelVersion } }
  dependsOn: [chatDeployment]
}

// ---------- Search ----------
resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: '${prefix}-search-${suffix}'
  location: location
  sku: { name: searchSku }
  properties: {
    replicaCount: 1
    partitionCount: 1
    authOptions: { aadOrApiKey: { aadAuthFailureMode: 'http401WithBearerChallenge' } }
    semanticSearch: searchSku == 'free' ? 'disabled' : 'free'
  }
}

// ---------- App hosting ----------
resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: take('${prefix}acr${suffix}', 50)
  location: location
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-env-${suffix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-api'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      ingress: { external: true, targetPort: 8000 }
      registries: [{ server: registry.properties.loginServer, identity: 'system' }]
    }
    template: {
      containers: [{
        name: 'api'
        image: image
        resources: { cpu: json('0.5'), memory: '1Gi' }
        env: [
          { name: 'PG_MODE', value: 'azure' }
          { name: 'AZURE_OPENAI_ENDPOINT', value: openai.properties.endpoint }
          { name: 'AZURE_OPENAI_CHAT_DEPLOYMENT', value: chatDeployment.name }
          { name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT', value: embeddingDeployment.name }
          { name: 'AZURE_SEARCH_ENDPOINT', value: 'https://${search.name}.search.windows.net' }
          { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', value: appInsights.properties.ConnectionString }
        ]
        probes: [{ type: 'Liveness', httpGet: { path: '/health', port: 8000 } }]
      }]
      scale: { minReplicas: 0, maxReplicas: 2 } // scale to zero when idle to save cost
    }
  }
}

// ---------- Least-privilege access for the app's managed identity ----------
var roles = {
  openaiUser: '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd'      // Cognitive Services OpenAI User
  searchIndexReader: '1407120a-92aa-4202-b7e9-c0e197c71c8f' // Search Index Data Reader
  acrPull: '7f951dda-4ed3-4680-a7ca-43fe172d538d'          // AcrPull
}

resource openaiRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(openai.id, app.id, roles.openaiUser)
  scope: openai
  properties: {
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.openaiUser)
  }
}

resource searchRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(search.id, app.id, roles.searchIndexReader)
  scope: search
  properties: {
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.searchIndexReader)
  }
}

resource acrRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, app.id, roles.acrPull)
  scope: registry
  properties: {
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.acrPull)
  }
}

output apiUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output openaiEndpoint string = openai.properties.endpoint
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output registryServer string = registry.properties.loginServer
