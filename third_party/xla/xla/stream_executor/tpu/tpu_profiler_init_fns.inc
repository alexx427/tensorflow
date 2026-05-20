#include "third_party/absl/base/call_once.h"
#include "xla/stream_executor/tpu/tpu_api.h"
#include "xla/stream_executor/tpu/tpu_profiler_c_api.h"

namespace {

absl::Status DoSetTpuProfilerApiFns(
    void* library_handle) {  // TENSORFLOW_STATUS_OK
  static TfTpu_ProfilerApiFn profiler_api_fn;
  TfTpu_ProfilerApiFn* temp = &profiler_api_fn;
        TFTPU_SET_FN(temp, TpuProfiler_Create);
        TFTPU_SET_FN(temp, TpuProfiler_Destroy);
        TFTPU_SET_FN(temp, TpuProfiler_Start);
        TFTPU_SET_FN(temp, TpuProfiler_Stop);
        TFTPU_SET_FN(temp, TpuProfiler_CollectData);

        TFTPU_SET_FN(temp, TpuStatus_New);
        TFTPU_SET_FN(temp, TpuStatus_Free);
        TFTPU_SET_FN(temp, TpuStatus_Message);
        TFTPU_SET_FN(temp, TpuStatus_Code);

  stream_executor::tpu::SetProfilerApiFn(&profiler_api_fn);
  return absl::OkStatus();
}

absl::Status SetTpuProfilerApiFns(void* library_handle) {
  absl::call_once(
      ::stream_executor::tpu::g_tpu_profiler_init_once, [library_handle]() {
        DoSetTpuProfilerApiFns(library_handle).IgnoreError();
      });
  return absl::OkStatus();
}

}  // namespace
