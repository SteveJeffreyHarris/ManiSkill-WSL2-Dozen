#include <vulkan/vulkan_core.h>
#include <vulkan/vk_layer.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

static PFN_vkGetInstanceProcAddr gNextGetInstanceProcAddr = nullptr;
static PFN_vkEnumerateDeviceExtensionProperties gNextEnumerateDeviceExtensionProperties = nullptr;
static PFN_vkCreateDevice gNextCreateDevice = nullptr;
static VkInstance gLastInstance = VK_NULL_HANDLE;
static std::map<VkDevice, PFN_vkGetDeviceProcAddr> gDeviceDispatch;

static VKAPI_ATTR VkResult VKAPI_CALL compatEnumerateDeviceExtensionProperties(
    VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
static VKAPI_ATTR VkResult VKAPI_CALL compatCreateDevice(VkPhysicalDevice,
                                                         const VkDeviceCreateInfo *,
                                                         const VkAllocationCallbacks *, VkDevice *);
static VKAPI_ATTR VkResult VKAPI_CALL compatCreateGraphicsPipelines(
    VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo *,
    const VkAllocationCallbacks *, VkPipeline *);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compatGetDeviceProcAddr(VkDevice, const char *);

static const VkLayerInstanceCreateInfo *findInstanceLayerInfo(const VkInstanceCreateInfo *info) {
  for (auto *base = static_cast<const VkBaseInStructure *>(info->pNext); base;
       base = base->pNext) {
    if (base->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO) {
      auto *layer = reinterpret_cast<const VkLayerInstanceCreateInfo *>(base);
      if (layer->function == VK_LAYER_LINK_INFO) return layer;
    }
  }
  return nullptr;
}

static const VkLayerDeviceCreateInfo *findDeviceLayerInfo(const VkDeviceCreateInfo *info) {
  for (auto *base = static_cast<const VkBaseInStructure *>(info->pNext); base;
       base = base->pNext) {
    if (base->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) {
      auto *layer = reinterpret_cast<const VkLayerDeviceCreateInfo *>(base);
      if (layer->function == VK_LAYER_LINK_INFO) return layer;
    }
  }
  return nullptr;
}

static VKAPI_ATTR VkResult VKAPI_CALL compatCreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                                                           const VkAllocationCallbacks *pAllocator,
                                                           VkInstance *pInstance) {
  auto *layerInfo = findInstanceLayerInfo(pCreateInfo);
  if (!layerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  gNextGetInstanceProcAddr = layerInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(
      gNextGetInstanceProcAddr(nullptr, "vkCreateInstance"));
  return nextCreate(pCreateInfo, pAllocator, pInstance);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compatGetInstanceProcAddr(VkInstance instance,
                                                                         const char *pName) {
  if (instance) gLastInstance = instance;
  if (!std::strcmp(pName, "vkCreateInstance")) return reinterpret_cast<PFN_vkVoidFunction>(compatCreateInstance);
  if (!std::strcmp(pName, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(compatGetDeviceProcAddr);
  if (!std::strcmp(pName, "vkEnumerateDeviceExtensionProperties")) {
    if (gNextGetInstanceProcAddr)
      gNextEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
          gNextGetInstanceProcAddr(instance, pName));
    return reinterpret_cast<PFN_vkVoidFunction>(compatEnumerateDeviceExtensionProperties);
  }
  if (!std::strcmp(pName, "vkCreateDevice")) {
    if (gNextGetInstanceProcAddr)
      gNextCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(gNextGetInstanceProcAddr(instance, pName));
    return reinterpret_cast<PFN_vkVoidFunction>(compatCreateDevice);
  }
  if (gNextGetInstanceProcAddr) return gNextGetInstanceProcAddr(instance, pName);
  return nullptr;
}

static VKAPI_ATTR VkResult VKAPI_CALL compatEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char *pLayerName, uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties) {
  if (!gNextGetInstanceProcAddr) return VK_ERROR_INITIALIZATION_FAILED;
  auto next = gNextEnumerateDeviceExtensionProperties;
  if (!next)
    next = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        gNextGetInstanceProcAddr(gLastInstance, "vkEnumerateDeviceExtensionProperties"));
  if (!next) return VK_ERROR_INITIALIZATION_FAILED;
  uint32_t count = 0;
  VkResult r = next(physicalDevice, pLayerName, &count, nullptr);
  if (r != VK_SUCCESS) return r;
  std::vector<VkExtensionProperties> props(count);
  if (count) r = next(physicalDevice, pLayerName, &count, props.data());
  if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
  props.resize(count);
  bool has = std::any_of(props.begin(), props.end(), [](const VkExtensionProperties &e) {
    return !std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
  });
  uint32_t outCount = count + (has ? 0 : 1);
  if (!pProperties) {
    *pPropertyCount = outCount;
    return VK_SUCCESS;
  }
  if (*pPropertyCount < outCount) {
    *pPropertyCount = outCount;
    return VK_INCOMPLETE;
  }
  if (count) std::memcpy(pProperties, props.data(), count * sizeof(VkExtensionProperties));
  if (!has) {
    std::memset(&pProperties[count], 0, sizeof(VkExtensionProperties));
    std::strcpy(pProperties[count].extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
    pProperties[count].specVersion = 1;
  }
  *pPropertyCount = outCount;
  return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL compatCreateDevice(VkPhysicalDevice physicalDevice,
                                                         const VkDeviceCreateInfo *pCreateInfo,
                                                         const VkAllocationCallbacks *pAllocator,
                                                         VkDevice *pDevice) {
  auto *layerInfo = findDeviceLayerInfo(pCreateInfo);
  if (!layerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  auto nextGetDeviceProcAddr = layerInfo->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  auto nextCreate = gNextCreateDevice;
  if (!nextCreate)
    nextCreate = reinterpret_cast<PFN_vkCreateDevice>(
        gNextGetInstanceProcAddr(gLastInstance, "vkCreateDevice"));
  if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

  std::vector<const char *> extensions;
  for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
    if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                    VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME) != 0) {
      extensions.push_back(pCreateInfo->ppEnabledExtensionNames[i]);
    }
  }

  auto *head = const_cast<VkBaseInStructure *>(static_cast<const VkBaseInStructure *>(pCreateInfo->pNext));
  VkBaseInStructure *removed = nullptr;
  VkBaseInStructure *previous = nullptr;
  for (auto *cur = head; cur; cur = const_cast<VkBaseInStructure *>(cur->pNext)) {
    if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
      removed = cur;
      break;
    }
    previous = cur;
  }
  const VkBaseInStructure *removedNext = nullptr;
  if (removed) {
    removedNext = removed->pNext;
    if (previous)
      previous->pNext = removed->pNext;
    else
      head = const_cast<VkBaseInStructure *>(removed->pNext);
  }

  VkDeviceCreateInfo info = *pCreateInfo;
  info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  info.ppEnabledExtensionNames = extensions.data();
  info.pNext = head;
  VkResult r = nextCreate(physicalDevice, &info, pAllocator, pDevice);
  if (removed) {
    if (previous)
      previous->pNext = removed;
    else
      head = removed;
    removed->pNext = removedNext;
  }
  if (r == VK_SUCCESS) gDeviceDispatch[*pDevice] = nextGetDeviceProcAddr;
  return r;
}

static VKAPI_ATTR void VKAPI_CALL compatCmdSetCullModeEXT(VkCommandBuffer, VkCullModeFlags) {}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compatGetDeviceProcAddr(VkDevice device,
                                                                       const char *pName) {
  if (!std::strcmp(pName, "vkCmdSetCullModeEXT"))
    return reinterpret_cast<PFN_vkVoidFunction>(compatCmdSetCullModeEXT);
  if (!std::strcmp(pName, "vkCreateGraphicsPipelines"))
    return reinterpret_cast<PFN_vkVoidFunction>(compatCreateGraphicsPipelines);
  auto it = gDeviceDispatch.find(device);
  if (it != gDeviceDispatch.end()) return it->second(device, pName);
  return nullptr;
}

static VKAPI_ATTR VkResult VKAPI_CALL compatCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo *pCreateInfos, const VkAllocationCallbacks *pAllocator,
    VkPipeline *pPipelines) {
  auto it = gDeviceDispatch.find(device);
  if (it == gDeviceDispatch.end()) return VK_ERROR_INITIALIZATION_FAILED;
  auto next = reinterpret_cast<PFN_vkCreateGraphicsPipelines>(
      it->second(device, "vkCreateGraphicsPipelines"));
  if (!next) return VK_ERROR_INITIALIZATION_FAILED;

  std::vector<VkGraphicsPipelineCreateInfo> infos(pCreateInfos, pCreateInfos + createInfoCount);
  std::vector<std::vector<VkDynamicState>> states(createInfoCount);
  std::vector<VkPipelineDynamicStateCreateInfo> dynamicInfos(createInfoCount);
  for (uint32_t i = 0; i < createInfoCount; ++i) {
    auto *d = infos[i].pDynamicState;
    if (!d) continue;
    for (uint32_t j = 0; j < d->dynamicStateCount; ++j) {
      if (d->pDynamicStates[j] != VK_DYNAMIC_STATE_CULL_MODE) states[i].push_back(d->pDynamicStates[j]);
    }
    dynamicInfos[i] = *d;
    dynamicInfos[i].dynamicStateCount = static_cast<uint32_t>(states[i].size());
    dynamicInfos[i].pDynamicStates = states[i].data();
    infos[i].pDynamicState = &dynamicInfos[i];
  }
  return next(device, pipelineCache, createInfoCount, infos.data(), pAllocator, pPipelines);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount, VkLayerProperties *pProperties) {
  if (!pProperties) {
    *pPropertyCount = 1;
    return VK_SUCCESS;
  }
  if (*pPropertyCount < 1) {
    *pPropertyCount = 1;
    return VK_INCOMPLETE;
  }
  std::memset(pProperties, 0, sizeof(VkLayerProperties));
  std::strcpy(pProperties->layerName, "VK_LAYER_DOZEN_compat");
  pProperties->specVersion = VK_API_VERSION_1_2;
  pProperties->implementationVersion = 1;
  std::strcpy(pProperties->description, "Dozen compatibility layer for SAPIEN");
  *pPropertyCount = 1;
  return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
  if (!pProperties) {
    *pPropertyCount = 0;
    return VK_SUCCESS;
  }
  *pPropertyCount = 0;
  return VK_SUCCESS;
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                         const char *pName) {
  return compatGetInstanceProcAddr(instance, pName);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                       const char *pName) {
  return compatGetDeviceProcAddr(device, pName);
}
