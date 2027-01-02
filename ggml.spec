# Standalone ggml for OpenMandriva — shared by llama-cpp, whisper-cpp, …
# Optional accelerators ship as separate backend packages so non-AMD systems
# do not pull ROCm, and so Vulkan/OpenCL/BLAS can be installed independently.

# ROCm/HIP backend for AMD GPUs. Host CPU can be anything (Zen, Intel, ARM, …);
# only the offload targets are AMD gfx* ISAs (see %%{rocm_gpu_targets}).
# Build HIP on all arches; opt out with --without rocm only if a builder
# truly lacks the stack.
%bcond_without rocm

# Intel SYCL/Level Zero plugin. Built from this source package so it
# cannot drift from ggml. icpx cannot share a compiler with the HIP/PGO
# build, so it is a second cmake (see %%install). aarch64 icpx treats
# __regcall as a no-op, so invoke_simd.hpp does not compile (ABF 725568).
# 1.4.0 includes that header from several kernels, not only the ESIMD
# TU that 0007 stubs, so the backend is x86_64 and znver1 only.
%ifarch x86_64 znver1
%bcond_without sycl
%else
%bcond_with sycl
%endif

%define libname %{mklibname ggml}
%define devname %{mklibname -d ggml}

Summary:		Tensor library for machine learning
Name:			ggml
Version:		1.4.0
Release:		1
License:		MIT
Group:			System/Libraries
%{!?rocm_llvm_maj_ver:%global rocm_llvm_maj_ver 23}
URL:			https://github.com/ggml-org/ggml
Source0:		https://github.com/ggml-org/ggml/archive/refs/tags/v%{version}/ggml-%{version}.tar.gz

# Backend DSO search path (baked into libggml via GGML_BACKEND_DIR)
%global backend_dir %{_libdir}/ggml-backends-%{version}

# Prefer -O3 over distro -Os for throughput-sensitive tensor kernels (all arches)
%global optflags %{optflags} -O3

# BLAS / Vulkan / OpenCL (optional at runtime; needed to *build* the plugins)
BuildRequires:	pkgconfig(openblas)
BuildRequires:	pkgconfig(vulkan)
BuildRequires:	cmake(glslang)
BuildRequires:	cmake(SPIRV-Headers)
BuildRequires:	pkgconfig(shaderc)
BuildRequires:	glslang
BuildRequires:	glslc
BuildRequires:	pkgconfig(OpenCL-Headers)
BuildRequires:	pkgconfig(OpenCL)
%if %{with rocm}
BuildRequires:	rocm-rpm-macros
BuildRequires:	hipcc
BuildRequires:	rocminfo
# clang-offload-bundler / amdgcn-link for HIP fat binaries
BuildRequires:	clang-tools
BuildRequires:	rocm-hip-devel
BuildRequires:	rocm-comgr-devel
BuildRequires:	rocm-runtime-devel
BuildRequires:	rocblas-devel
BuildRequires:	hipblas-devel
BuildRequires:	hipsolver-devel
BuildRequires:	clang >= %{rocm_llvm_maj_ver}
%endif
%if %{with sycl}
# Host C files use system clang. icpx is the C++/device compiler.
BuildRequires:	intel-llvm
BuildRequires:	onemath-devel
BuildRequires:	onednn-devel
BuildRequires:	pkgconfig(level-zero) >= 1.32.0
%endif

# ggml-config.cmake lists optional backends (CUDA, DNNL, …) as hard deps — drop them
%global __requires_exclude cmake\\((hip|roc|mkl|intelsycl|cudatoolkit|CUDAToolkit|dnnl|DNNL|openvino|OpenVINO|sycl|SYCL).*

BuildSystem:	cmake
BuildOption:	-DGGML_NATIVE:BOOL=OFF
# Use LTO (also via distro -flto in optflags). Re-disable only if a real
# failure is found, with a comment describing it.
BuildOption:	-DGGML_LTO:BOOL=ON
BuildOption:	-DGGML_BACKEND_DL:BOOL=ON
BuildOption:	-DGGML_BACKEND_DIR=%{backend_dir}
BuildOption:	-DGGML_CPU:BOOL=ON
BuildOption:	-DGGML_CPU_ALL_VARIANTS:BOOL=ON
BuildOption:	-DGGML_VULKAN:BOOL=ON
BuildOption:	-DGGML_OPENCL:BOOL=ON
BuildOption:	-DGGML_BLAS:BOOL=ON
BuildOption:	-DGGML_BLAS_VENDOR=OpenBLAS
# Tests are not installed; needed as offline PGO training binaries (see %pgo).
BuildOption:	-DGGML_BUILD_TESTS:BOOL=ON
BuildOption:	-DGGML_BUILD_EXAMPLES:BOOL=OFF
BuildOption:	-DGGML_CUDA:BOOL=OFF
BuildOption:	-DCMAKE_C_COMPILER=clang
# Host CPU baseline ISA (independent of GPU backend; ALL_VARIANTS still ships
# higher plugins for runtime dispatch). znver1 (Zen 1) has AVX2+FMA+F16C;
# no AVX-512 until Zen 4.
%ifarch znver1
BuildOption:	-DGGML_AVX:BOOL=ON
BuildOption:	-DGGML_AVX2:BOOL=ON
BuildOption:	-DGGML_FMA:BOOL=ON
BuildOption:	-DGGML_F16C:BOOL=ON
BuildOption:	-DGGML_AVX512:BOOL=OFF
%else
BuildOption:	-DGGML_AVX:BOOL=OFF
BuildOption:	-DGGML_AVX2:BOOL=OFF
BuildOption:	-DGGML_FMA:BOOL=OFF
BuildOption:	-DGGML_F16C:BOOL=OFF
BuildOption:	-DGGML_AVX512:BOOL=OFF
%endif
# 0.28 removed GGML_CPU_AARCH64. 1.1.1 still has no such option.
# ALL_VARIANTS still builds the ARM plugins.
%ifnarch %{aarch64}
BuildOption:	-DGGML_OPENCL_USE_ADRENO_KERNELS:BOOL=OFF
%endif
# Qualcomm's prebuilt Adreno library is downloaded at configure time.
# The build has no network, and that blob is not built from source.
BuildOption:	-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS:BOOL=OFF
# Vulkan 1.4 FetchContent-downloads Shaderc. Link the packaged library.
BuildOption:	-DGGML_VULKAN_SYSTEM_SHADERC:BOOL=ON
%if %{with rocm}
# Modern HIP: host CXX and HIP language both use clang++ (not the hipcc
# wrapper). CMake rejects CMAKE_HIP_COMPILER=hipcc. Using CXX=hipcc is
# legacy and also breaks aarch64 multi-ISA CPU plugins (SVE host objects
# get -march=…+sve but hipcc still errors "target without sve").
# hipcc remains a BuildRequires for the ROCm driver stack / hipconfig.
BuildOption:	-DCMAKE_CXX_COMPILER=clang++
BuildOption:	-DCMAKE_HIP_COMPILER=clang++
BuildOption:	-DGGML_HIP:BOOL=ON
BuildOption:	-DGGML_HIP_GRAPHS:BOOL=OFF
BuildOption:	-DGGML_HIP_RCCL:BOOL=OFF
# Quote targets: ';' must not split the conf-script for-loop / shell words
BuildOption:	-DGPU_TARGETS="%{rocm_gpu_targets}"
BuildOption:	-DAMDGPU_TARGETS="%{rocm_gpu_targets}"
BuildOption:	-DCMAKE_HIP_ARCHITECTURES="%{rocm_gpu_targets}"
# Ensure device bitcode is found during enable_language(HIP) try-compile.
# clang compiles every --offload-arch in one process. That SIGKILL'd
# mmvq.cu on the 64G x86 builders (684130). One device arch at a time
# keeps the full GPU target list. aarch64 already linked this HIP build.
%ifnarch aarch64
BuildOption:	-DCMAKE_HIP_FLAGS="--rocm-path=%{_prefix} --rocm-device-lib-path=%{_libdir}/amdgcn/bitcode --offload-jobs=1"
%else
BuildOption:	-DCMAKE_HIP_FLAGS="--rocm-path=%{_prefix} --rocm-device-lib-path=%{_libdir}/amdgcn/bitcode"
%endif
BuildOption:	-DCMAKE_PREFIX_PATH=%{_prefix}
%else
BuildOption:	-DCMAKE_CXX_COMPILER=clang++
BuildOption:	-DGGML_HIP:BOOL=OFF
%endif

# 0001 dropped: 1.2.0 already passes short vectors to the CDNA MFMA
#      bf16 builtins.
# 0003 dropped: 1.4 split test-backend-ops into tests/test-backend-ops/*.cpp.
#      -o still skips inside eval_perf via matches_filter, so the old
#      progress counter is not needed for PGO.

# 0002: test-quantize-{perf,fns} resolve ggml_get_type_traits_cpu and
#      ggml_cpu_init through get_proc_address when GGML_BACKEND_DL is on
#      (ABF 690551). The export itself is in 0004's ggml-cpu.cpp so that
#      file is not split across patches.
# 0004: GGML_MAX_NAME 160 (sd.cpp Flux/SDXL tensor names) + ComfyUI
#      int8_tensorwise/convrot ops. CPU + Vulkan native; HIP uses
#      hipblasGemmEx I8→I32 with a naive kernel fallback (Vega etc.).
#      Upstream 1.4.0 is OP_COUNT 101 and RPC 12.0.0. The two extra ops
#      make OP_COUNT 103 and RPC patch 12.0.1. 0009 moves the
#      test-backend-ops count. Those ops stay in TEST_GROUP_OTHER.
#      The get_proc_address quantize exports stay in this ggml-cpu.cpp
#      hunk (ABF 649598: "CPU backend does not export quantize API").
#      I8 MUL_MAT support is checked before the F32/BF16 result gate.
#      Inside that expression, clang reports "expected expression" on a
#      case label (ABF 690537).
#      Vulkan pipeline fields live in ggml-vulkan-types.h and push
#      constants in ggml-vulkan-push-constants.h. 1.4 dispatches MUL_MAT
#      through ggml_cuda_op_mul_mat, so the I8 kernel returns from
#      ggml_cuda_mul_mat in mm.cu before the separate scale pass.
# 0005: oneMath's generic BLAS implements trsm but not trsm_batch.
#      solve_tri loops column_major::trsm. SYCL only.
# 0006: icpx's spir64 device pass keeps the host __ARM_NEON / SVE macros.
#      Including arm_neon.h there never returns from Itanium mangling.
#      Host compiles do not define __SYCL_DEVICE_ONLY__, so CPU/HIP
#      still include the headers.
# 0007: icpx on aarch64 treats __regcall as a no-op, so invoke_simd.hpp
#      redefines one template twice (ABF 702842). That kernel is Xe dpas.
#      1.4.0 also includes the header from xmx-compat.hpp (ABF 725568),
#      so the SYCL backend is not built on aarch64. The stub stays for
#      this one TU. The cpp is included twice. The guard starts after
#      the NW preamble.
# 0008: the Vulkan backend downloads Shaderc at configure time. Cooker
#      already has shaderc, and the build has no network (ABF 725460).
# 0009: test-backend-ops/common.h still asserted GGML_OP_COUNT == 101
#      after 0004 added two ops (ABF 725485).
# 0010: 1.4.0 calls ggml_get_type_traits_cpu directly from the q8_0
#      nrc=2 test and the PTQ1_0 round trip. 0002 does not rewrite
#      those, so test-quantize-fns does not link when the CPU backend
#      is a plugin (ABF 725502).
# 0011: device -g is stored in the HIP fatbin. Twelve gfx targets then
#      make libggml-hip.so larger than 2GB, so R_X86_64_PC32 (725567)
#      and, with -mcmodel=large, R_X86_64_TLSGD / R_X86_64_PLT32 (725571)
#      cannot reach. -Xarch_device -g0 drops that debug and leaves host -g.
# Keep after all preamble tags: %patchlist is a section-like directive.
%patchlist
0002-backend-dl-quantize-tests.patch
0004-max-name-160-and-i8-convrot.patch
0005-solve-tri-trsm-loop.patch
0006-sycl-device-skip-arm-neon.patch
0007-sycl-esimd-skip-aarch64.patch
0008-vulkan-system-shaderc.patch
0009-test-backend-ops-op-count.patch
0010-quantize-tests-1.4-calls.patch
0011-hip-device-no-debug.patch

%description
ggml is a tensor library for machine learning with integer quantization
and multi-ISA CPU backends. Optional accelerators are separate packages:

* %{name}-backend-blas — OpenBLAS
* %{name}-backend-vulkan — Vulkan
* %{name}-backend-opencl — OpenCL
* %{name}-backend-hip — AMD ROCm/HIP (any host CPU with an AMD GPU)
* %{name}-backend-sycl — Intel GPU via DPC++ / Level Zero

Used system-wide by llama-cpp, whisper-cpp, stable-diffusion.cpp
and other consumers via find_package(ggml) / *_USE_SYSTEM_GGML.

Tensor names are 160 bytes (GGML_MAX_NAME) so Flux/SDXL graphs fit.
ComfyUI int8_tensorwise/convrot models use extra I8 kernels on CPU,
Vulkan (integerDotProduct) and HIP (hipBLAS I8 GEMM or a portable
fallback). Llama/whisper never emit those ops.

Runtime library: %{libname}. Development files: %{devname}.

%package -n %{libname}
Summary:	Shared libraries for %{name}
Group:		System/Libraries
# File hand-off from llama-cpp which previously shipped these libraries.
# Rebuild llama-cpp with -DLLAMA_USE_SYSTEM_GGML=ON in the same repo push.
Conflicts:	llama-cpp < b10107-11
# Soft deps: useful everywhere, no ROCm. HIP stays Suggests only.
Recommends:	%{name}-backend-blas%{?_isa} = %{EVRD}
Recommends:	%{name}-backend-vulkan%{?_isa} = %{EVRD}
Suggests:	%{name}-backend-opencl%{?_isa} = %{EVRD}
%if %{with rocm}
Suggests:	%{name}-backend-hip%{?_isa} = %{EVRD}
%endif
%if %{with sycl}
Suggests:	%{name}-backend-sycl%{?_isa} = %{EVRD}
%endif

%description -n %{libname}
Shared libraries for ggml (libggml, libggml-base) and multi-ISA CPU
backend plugins. Optional GPU/BLAS plugins are separate packages.

%package -n %{devname}
Summary:	Development files for %{name}
Group:		Development/C++
Requires:	%{libname}%{?_isa} = %{EVRD}
Provides:	%{name}-devel = %{EVRD}

%description -n %{devname}
Headers, pkg-config and CMake package config for ggml.
Runtime backends are optional plugins; install the matching
%{name}-backend-* packages as needed.

%package backend-blas
Summary:	OpenBLAS backend plugin for %{name}
Group:		System/Libraries
Requires:	%{libname}%{?_isa} = %{EVRD}

%description backend-blas
ggml backend plugin using OpenBLAS for accelerated matrix ops on CPU.

%package backend-vulkan
Summary:	Vulkan backend plugin for %{name}
Group:		System/Libraries
Requires:	%{libname}%{?_isa} = %{EVRD}

%description backend-vulkan
ggml backend plugin using the Vulkan API (cross-vendor GPU support).

%package backend-opencl
Summary:	OpenCL backend plugin for %{name}
Group:		System/Libraries
Requires:	%{libname}%{?_isa} = %{EVRD}

%description backend-opencl
ggml backend plugin using OpenCL (cross-vendor GPU / accelerator support).

%if %{with rocm}
%package backend-hip
Summary:	AMD ROCm/HIP backend plugin for %{name}
Group:		System/Libraries
Requires:	%{libname}%{?_isa} = %{EVRD}

%description backend-hip
ggml backend plugin for AMD GPUs via ROCm/HIP (multi-arch fat binary).
%endif

%if %{with sycl}
%package backend-sycl
Summary:	Intel GPU SYCL backend plugin for %{name}
Group:		System/Libraries
Requires:	%{libname}%{?_isa} = %{EVRD}

%description backend-sycl
ggml backend plugin for Intel GPUs. Built with the DPC++ compiler
(icpx), Level Zero, oneMath's generic SYCL BLAS and oneDNN.
%endif

# Prefer clang; for HIP, strip host-only -m* flags that break device compiles.
# Preserve any pre-set CFLAGS/CXXFLAGS/LDFLAGS (rpm injects -fprofile-* for %pgo
# via the process environment before %conf; do not rebuild from bare %%{optflags}).
%conf -p
export HIP_DEVICE_LIB_PATH=%{_libdir}/amdgcn/bitcode
export ROCM_PATH=%{_prefix}
export HIP_PATH=%{_prefix}
export CC=clang
_cbase=${CFLAGS:-%{optflags}}
_lbase=${LDFLAGS:-%{?__global_ldflags}}
_cflags=$(printf '%s' "$_cbase" | sed -E \
	's/-mfpmath=[^ ]+//g; s/ -m[a-z0-9+.=]+//g; s/-fstack-protector-(strong|all)/-Xarch_host -fstack-protector-\1/g; s/-fcf-protection[^ ]*//g')
_ldflags=$(printf '%s' "$_lbase" | sed -E \
	's/-mfpmath=[^ ]+//g; s/ -m[a-z0-9+.=]+//g; s/-fcf-protection[^ ]*//g')
# PGO instrumentation (from rpm %%pgo):
# 1) Clang defaults to x86_64-pc-linux-gnu but OMV ships libclang_rt.profile.a
#    under *-openmandriva-linux-gnu — force that triple when profiling.
# 2) hipcc must not pass -fprofile-* to the device side (undefined
#    __llvm_profile_*_gpu). Scope PGO to host via -Xarch_host on CXXFLAGS.
if printf '%s' "$_cflags" | grep -q 'fprofile-'; then
	# Clang defaults to *-pc-linux-gnu but OMV ships libclang_rt.profile under
	# the distro triple. Use the rpm target triple so this works for every
	# supported arch (x86_64/znver*, aarch64, riscv64, loongarch64, …) and
	# for alternate libcs (gnu vs musl via %%{_gnu}).
	# Equivalent to %%{_target} on normal OMV builds.
	_pgo_tgt=%{_arch}-%{_target_vendor}-%{_target_os}%{_gnu}
	case " $_cflags " in
	*"--target="*) ;;
	*)
		_cflags="$_cflags --target=$_pgo_tgt"
		_ldflags="$_ldflags --target=$_pgo_tgt"
		;;
	esac
	# Default value-profile site budget is tiny; instrumented test-backend-ops
	# then floods stderr with "Running out of static counters" (tens of GB).
	# More counters per site cuts the spam and keeps more VP data for PGO.
	case " $_cflags " in
	*"-vp-counters-per-site="*) ;;
	*)
		_cflags="$_cflags -mllvm -vp-counters-per-site=16"
		;;
	esac
fi
export CFLAGS="$_cflags"
export LDFLAGS="$_ldflags"
# Host C++ is always clang++ (HIP device code uses CMAKE_HIP_COMPILER=hipcc).
export CXX=clang++
export CXXFLAGS="$_cflags"

# Nested ExternalProject (vulkan-shaders-gen) configures a *new* CMake at
# %build time and inherits process-environment CFLAGS/LDFLAGS — not the
# flags baked into the parent CMake cache. Those env flags still carry
# -fprofile-* from rpm PGO, but not our --target=*-openmandriva-linux-gnu
# fix, so the nested compiler self-test fails looking for
# libclang_rt.profile.a under the default *-pc-linux-gnu triple.
# vulkan-shaders-gen is a one-shot host tool (shader embedder); strip PGO
# from the environment so it configures cleanly. Main libraries already
# have PGO flags in the CMake cache from %conf above.
%build -p
_strip_pgo() {
	printf '%s' "$1" | sed -E 's/(^| )-fprofile-[^ ]+//g; s/  +/ /g; s/^ //; s/ $//'
}
if printf '%s' "${CFLAGS-}${CXXFLAGS-}${LDFLAGS-}" | grep -q 'fprofile-'; then
	export CFLAGS="$(_strip_pgo "${CFLAGS-}")"
	export CXXFLAGS="$(_strip_pgo "${CXXFLAGS-}")"
	export LDFLAGS="$(_strip_pgo "${LDFLAGS-}")"
	export FFLAGS="$(_strip_pgo "${FFLAGS-}")"
	export FCFLAGS="$(_strip_pgo "${FCFLAGS-}")"
fi
%ifnarch aarch64
# Device codegen is one arch at a time (--offload-jobs=1 above), but ninja
# would still launch one clang per CPU. Six of those fit a 64G builder;
# the full nproc set does not. aarch64 already linked this HIP build.
export CMAKE_BUILD_PARALLEL_LEVEL=6
%endif

# Profile-guided optimization training (pass 1 instrumented binaries).
# Offline synthetic workloads only — no models, no network.
# Host/CPU focused: portable on ABF builders without a GPU; device kernels
# are not improved by host PGO anyway.
#
# Plugins land next to the test binary under _OMV_rpm_build/bin and are
# discovered via the executable directory; libggml*.so live under src/.
# test-quantize-* work with GGML_BACKEND_DL via 0002 and the export in 0004.
#
# mock rpmbuild_timeout is 40h for the *whole* build (two compiles + training).
# ABF 648966 (aarch64) was SIGKILL'd at 144308s during test-backend-ops perf:
# LIGHTNING_INDEXER(kv=65536,nb=2048) is ~50 min/case at ~3 GFLOPS on Altra,
# plus an equal-cost warmup — ~31h for that op alone. znver1/x86_64 only just
# finished the full suite (~37.6h). There is no --exclude; -o is include-only.
%pgo
# Absolute paths: long training runs can outlive relative cwd assumptions, and
# bash reports missing .so as "No such file or directory" for the binary.
_bd="$PWD/_OMV_rpm_build"
_bin="$_bd/bin"
_src="$_bd/src"
export LD_LIBRARY_PATH="$_src:$_bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -x "$_bin/test-backend-ops" ] || [ ! -x "$_bin/test-quantize-perf" ]; then
	echo "PGO: expected test binaries under $_bin — listing:"
	ls -la "$_bin" 2>/dev/null || true
	exit 1
fi

# 20h budget inside %%pgo leaves room for pass-2 rebuild before the 40h kill.
# date(1) rather than $SECONDS: rpm scriptlets are /bin/sh -e (not always bash).
_pgo_start=$(date +%s)
_pgo_budget=$((20 * 3600))

# Drop compiler-rt VP spam from training logs (still fixable at compile time
# via -vp-counters-per-site in %%conf; this is belt-and-suspenders for ABF logs).
# timeout is best-effort: SIGTERM mid-run may not dump that process's raw
# profiles, so keep LIGHTNING_INDEXER out rather than relying on the cap.
_pgo_run() {
	_left=$((_pgo_start + _pgo_budget - $(date +%s)))
	if [ "$_left" -le 30 ]; then
		echo "PGO: time budget exhausted, skipping: $*"
		return 0
	fi
	echo "PGO: [$((_left / 60)) min left] $*"
	_rc=0
	if command -v timeout >/dev/null 2>&1; then
		timeout --kill-after=30 "$_left" "$@" \
			2> >(grep -v --line-buffered 'LLVM Profile Warning' >&2) || _rc=$?
	else
		"$@" 2> >(grep -v --line-buffered 'LLVM Profile Warning' >&2) || _rc=$?
	fi
	if [ "$_rc" -eq 124 ] || [ "$_rc" -eq 137 ]; then
		echo "PGO: timed out, keeping profiles from earlier steps: $*"
		return 0
	fi
	return "$_rc"
}

# Quantize / dequant / vec_dot hot paths on synthetic rows (best CPU plugin)
_pgo_run "$_bin/test-quantize-perf"

# Op microbenchmarks; -b CPU required (CPU devices are skipped without a filter).
# Same make_test_cases_perf() ops as upstream, minus LIGHTNING_INDEXER.
_pgo_ops='ADD,ADD_ID,ACC,ARGMAX,ARGSORT,COL2IM_1D,CONV_2D,CONV_2D_DW,CONV_3D'
_pgo_ops="$_pgo_ops,CONV_TRANSPOSE_2D,CPY,CUMSUM,FLASH_ATTN_EXT,GATED_DELTA_NET"
_pgo_ops="$_pgo_ops,IM2COL,MEAN,MUL_MAT,MUL_MAT_HADAMARD,MUL_MAT_ID,MUL_MAT_ID_FUSION"
_pgo_ops="$_pgo_ops,PAD_REFLECT_1D,ROPE,ROPE_BACK,SNAKE_FUSE,SOFT_MAX,SOLVE_TRI"
_pgo_ops="$_pgo_ops,SSM_CONV,SSM_CONV_BIAS_SILU,SSM_SCAN,SUM,SUM_ROWS,TOP_K,TRI"
_pgo_run "$_bin/test-backend-ops" perf -b CPU -o "$_pgo_ops"

# Cheap DeepSeek indexer shapes only (kv=256). Full kv=65536 is the timeout.
# Non-fatal: optional extra coverage, not the hot path.
_pgo_run "$_bin/test-backend-ops" perf -b CPU -o LIGHTNING_INDEXER -p 'kv=256' \
	|| echo "PGO: LIGHTNING_INDEXER kv=256 perf failed (continuing)"

# Broader op/branch coverage (correctness suite on CPU). Non-fatal: after a
# successful multi-hour perf run we still want the raw profiles even if the
# binary/libs vanish or the correctness suite fails. Do not pass -j: each
# worker is already N_THREADS=nproc, and 160 workers on Altra can OOM.
if [ -x "$_bin/test-backend-ops" ]; then
	_pgo_run "$_bin/test-backend-ops" test -b CPU \
		|| echo "PGO: test-backend-ops test failed (profiles from perf still kept)"
else
	echo "PGO: test-backend-ops missing after perf; keeping profiles from earlier steps"
	ls -la "$_bin" "$_src" 2>/dev/null || true
fi

# Backend plugins land in the backend dir; drop accidental copies of main libs
%install -a
mkdir -p %{buildroot}%{backend_dir}
rm -f %{buildroot}%{backend_dir}/libggml-base.so* \
	%{buildroot}%{backend_dir}/libggml.so* 2>/dev/null || true

%if %{with sycl}
# SYCL is not a BuildOption on the PGO/HIP build: icpx cannot share that
# compiler, and %%build runs twice (instrumented, then optimized). %%install
# runs once after the profile-use pass, with the PGO flags already popped.
# Do not move this into %%build.
#
# Host -march and -flto break spir64 device compilation. icpx does not
# search /usr/include, and its SYCL headers include CL/cl.h. A link of
# only .o files does not pull in libstdc++.
_top=$PWD
_flags=$(printf '%s' "%{optflags}" | sed -E 's/-flto//g; s/-g3//g; s/-gdwarf-4//g; s/-mfpmath=[^ ]+//g; s/ -m[a-z0-9+.=]+//g')
_flags="$_flags -g0 -I%{_includedir}"
_ldflags=$(printf '%s' "%{build_ldflags}" | sed -E 's/-flto//g; s/-mfpmath=[^ ]+//g; s/ -m[a-z0-9+.=]+//g')
export CFLAGS="$_flags"
export CXXFLAGS="$_flags"
export LDFLAGS="$_ldflags"
export CC=clang
mkdir -p %{_builddir}/bin
cat > %{_builddir}/bin/icpx << EOF
#!/bin/sh
link=1
for arg in "\$@"; do
	case "\$arg" in
	-c|-E|-S|-fsyntax-only) link=0 ;;
	esac
done
if [ "\$link" = 1 ]; then
	exec %{_libdir}/intel-llvm/bin/icpx "\$@" -lstdc++
else
	exec %{_libdir}/intel-llvm/bin/icpx "\$@"
fi
EOF
chmod 755 %{_builddir}/bin/icpx
export CXX="%{_builddir}/bin/icpx"
export CMAKE_GENERATOR=Ninja
export CMAKE_BUILD_DIR=_OMV_sycl_build
# CPU, Vulkan, OpenCL, BLAS and HIP are already produced by the main
# build. This tree only exists to install libggml-sycl.so.
%cmake \
	-DGGML_NATIVE:BOOL=OFF \
	-DGGML_LTO:BOOL=OFF \
	-DGGML_OPENMP:BOOL=OFF \
	-DGGML_BACKEND_DL:BOOL=ON \
	-DGGML_BACKEND_DIR=%{backend_dir} \
	-DGGML_CPU:BOOL=OFF \
	-DGGML_CPU_ALL_VARIANTS:BOOL=OFF \
	-DGGML_AVX:BOOL=OFF \
	-DGGML_AVX2:BOOL=OFF \
	-DGGML_AVX512:BOOL=OFF \
	-DGGML_VULKAN:BOOL=OFF \
	-DGGML_OPENCL:BOOL=OFF \
	-DGGML_BLAS:BOOL=OFF \
	-DGGML_HIP:BOOL=OFF \
	-DGGML_CUDA:BOOL=OFF \
	-DGGML_METAL:BOOL=OFF \
	-DGGML_RPC:BOOL=OFF \
	-DGGML_BUILD_TESTS:BOOL=OFF \
	-DGGML_BUILD_EXAMPLES:BOOL=OFF \
	-DGGML_SYCL:BOOL=ON \
	-DGGML_SYCL_TARGET=INTEL \
	-DGGML_SYCL_F16:BOOL=ON \
	-DGGML_SYCL_DNN:BOOL=ON \
	-DGGML_SYCL_SUPPORT_LEVEL_ZERO_API:BOOL=ON \
	-DCMAKE_SKIP_RPATH:BOOL=OFF \
	-DCMAKE_INSTALL_RPATH=%{_libdir}/intel-llvm/lib \
	-DCMAKE_MODULE_LINKER_FLAGS="$(printf '%%s' "$LDFLAGS" | sed -e 's#-Wl,--no-undefined##')"
# icpx -O3 -fsycl at full nproc is killed (711876). Two jobs fit a 64G builder.
ninja -v -j2
test -f bin/libggml-sycl.so
install -pm 755 bin/libggml-sycl.so %{buildroot}%{backend_dir}/libggml-sycl.so
cd "$_top"
unset CMAKE_BUILD_DIR
%endif

%files -n %{libname}
%license LICENSE
%{_libdir}/libggml.so.*
%{_libdir}/libggml-base.so.*
%dir %{backend_dir}
# CPU ISA variants only — no ROCm/Vulkan/OpenCL/BLAS/SYCL hard deps
%{backend_dir}/libggml-cpu-*.so

%files -n %{devname}
%doc README.md
%{_includedir}/ggml.h
%{_includedir}/ggml-*.h
%{_includedir}/gguf.h
%{_libdir}/libggml.so
%{_libdir}/libggml-base.so
%{_libdir}/cmake/ggml/
%{_libdir}/pkgconfig/ggml.pc

%files backend-blas
%{backend_dir}/libggml-blas.so

%files backend-vulkan
%{backend_dir}/libggml-vulkan.so

%files backend-opencl
%{backend_dir}/libggml-opencl.so

%if %{with rocm}
%files backend-hip
%{backend_dir}/libggml-hip.so
%endif

%if %{with sycl}
%files backend-sycl
%{backend_dir}/libggml-sycl.so
%endif
