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