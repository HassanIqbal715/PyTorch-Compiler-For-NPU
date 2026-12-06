#include "emunpu/device.h"
#include "executable_plugin.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
  iree_hal_executable_plugin_allocator_t host_allocator;
  emunpu_device_t *device;
} emunpu_plugin_t;

typedef struct {
  const float *A;
  size_t offset_A;
  const float *B;
  size_t offset_B;
  float *C;
  size_t offset_C;
  size_t M;
  size_t N;
  size_t K;
} emunpu_matmul_f32_params_t;

static int emunpu_matmul_f32_call(void *params_ptr, void *context,
                                  void *reserved) {
  (void)reserved;
  const emunpu_matmul_f32_params_t *params =
      (const emunpu_matmul_f32_params_t *)params_ptr;
  emunpu_plugin_t *plugin = (emunpu_plugin_t *)context;

  emunpu_device_t *dev = plugin->device;

  const uint32_t shape_A[2] = {(uint32_t)params->M, (uint32_t)params->K};
  const uint32_t shape_B[2] = {(uint32_t)params->K, (uint32_t)params->N};
  const uint32_t shape_C[2] = {(uint32_t)params->M, (uint32_t)params->N};
  const uint64_t bytes_A = (uint64_t)params->M * params->K * sizeof(float);
  const uint64_t bytes_B = (uint64_t)params->K * params->N * sizeof(float);
  const uint64_t bytes_C = (uint64_t)params->M * params->N * sizeof(float);

  emunpu_status_t status = EMUNPU_OK;
  emunpu_tensor_id_t a_id = 0, b_id = 0, c_id = 0;

#define CHECK(expr)                                                            \
  do {                                                                         \
    status = (expr);                                                           \
    if (status != EMUNPU_OK)                                                   \
      goto cleanup;                                                            \
  } while (0)

  CHECK(emunpu_device_alloc(dev, EMUNPU_DT_FP32, 2, shape_A, "A", &a_id));
  CHECK(emunpu_device_alloc(dev, EMUNPU_DT_FP32, 2, shape_B, "B", &b_id));
  CHECK(emunpu_device_alloc(dev, EMUNPU_DT_FP32, 2, shape_C, "C", &c_id));

  CHECK(emunpu_device_upload(dev, a_id, params->A + params->offset_A, bytes_A));
  CHECK(emunpu_device_upload(dev, b_id, params->B + params->offset_B, bytes_B));

  CHECK(emunpu_matmul(dev, NULL, c_id, a_id, b_id, (uint32_t)params->M,
                      (uint32_t)params->N, (uint32_t)params->K, 0));

  CHECK(
      emunpu_device_download(dev, c_id, params->C + params->offset_C, bytes_C));

#undef CHECK

cleanup:
  if (c_id != 0)
    emunpu_device_free(dev, c_id);
  if (b_id != 0)
    emunpu_device_free(dev, b_id);
  if (a_id != 0)
    emunpu_device_free(dev, a_id);
  return status == EMUNPU_OK ? 0 : -1;
}

static iree_hal_executable_plugin_status_t emunpu_plugin_load(
    const iree_hal_executable_plugin_environment_v0_t *environment,
    size_t param_count, const iree_hal_executable_plugin_string_pair_t *params,
    void **out_self) {

  (void)param_count;
  (void)params;

  emunpu_plugin_t *plugin = NULL;
  iree_hal_executable_plugin_status_t status =
      iree_hal_executable_plugin_allocator_malloc(
          environment->host_allocator, sizeof(*plugin), (void **)&plugin);
  if (status != 0) {
    return status;
  }

  plugin->host_allocator = environment->host_allocator;
  if (emunpu_device_create(0, &plugin->device) != EMUNPU_OK) {
    goto dv_err;
  }

  *out_self = plugin;

  return iree_hal_executable_plugin_ok_status();

dv_err:
  iree_hal_executable_plugin_allocator_free(plugin->host_allocator, plugin);
  return iree_hal_executable_plugin_status_from_code(
      IREE_HAL_EXECUTABLE_PLUGIN_STATUS_INTERNAL);
}

static void emunpu_plugin_unload(void *self) {
  if (!self)
    return;

  emunpu_plugin_t *plugin = (emunpu_plugin_t *)self;
  iree_hal_executable_plugin_allocator_t host_allocator =
      plugin->host_allocator;

  if (plugin->device)
    emunpu_device_destroy(plugin->device);

  iree_hal_executable_plugin_allocator_free(host_allocator, plugin);
}

static iree_hal_executable_plugin_status_t emunpu_plugin_resolve(
    void *self, const iree_hal_executable_plugin_resolve_params_v0_t *params,
    iree_hal_executable_plugin_resolution_t *out_resolution) {

  *out_resolution = 0;
  bool any_required_not_found = false;

  for (size_t i = 0; i < params->count; i++) {
    if (params->out_fn_ptrs[i] != NULL)
      continue;

    const char *symbol_name = params->symbol_names[i];
    bool is_optional =
        iree_hal_executable_plugin_import_is_optional(symbol_name);
    if (is_optional) {
      ++symbol_name;
    }

    if (iree_hal_executable_plugin_strcmp(symbol_name,
                                          "emunpu_matmul_f32_call") == 0) {
      params->out_fn_ptrs[i] = emunpu_matmul_f32_call;
      params->out_fn_contexts[i] = self;
    }
    else if (is_optional) {
      *out_resolution |= IREE_HAL_EXECUTABLE_PLUGIN_RESOLUTION_MISSING_OPTIONAL;
    }
    else {
      any_required_not_found = true;
    }
  }

  if (any_required_not_found) {
    return iree_hal_executable_plugin_status_from_code(
        IREE_HAL_EXECUTABLE_PLUGIN_STATUS_NOT_FOUND);
  }
  else {
    return iree_hal_executable_plugin_ok_status();
  }
}

IREE_HAL_EXECUTABLE_PLUGIN_EXPORT const iree_hal_executable_plugin_header_t **
iree_hal_executable_plugin_query(
    iree_hal_executable_plugin_version_t max_version, void *reserved) {
  (void)reserved;

  static const iree_hal_executable_plugin_header_t header = {
      .version = IREE_HAL_EXECUTABLE_PLUGIN_VERSION_LATEST,
      .name = "emunpu",
      .description = "emunpu NPU matmul plugin",
      .features = IREE_HAL_EXECUTABLE_PLUGIN_FEATURE_NONE,
      .sanitizer = IREE_HAL_EXECUTABLE_PLUGIN_SANITIZER_KIND,
  };

  static const iree_hal_executable_plugin_v0_t plugin = {
      .header = &header,
      .load = emunpu_plugin_load,
      .unload = emunpu_plugin_unload,
      .resolve = emunpu_plugin_resolve,
  };

  return max_version >= IREE_HAL_EXECUTABLE_PLUGIN_VERSION_LATEST
             ? (const iree_hal_executable_plugin_header_t **)&plugin
             : NULL;
}