{
  description = "RedQwen — Specialized HIP (RDNA4) + Zen 5 AVX-512 inference engine for Qwen4-35B-A3B";

  inputs = {
    nixpkgs.url = "nixpkgs";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      lib = pkgs.lib;
      rp = pkgs.rocmPackages;

      mkRedqwen = {
        gpuTarget ? "gfx1201",
        cpuArch ? "znver5",
      }:
        pkgs.stdenv.mkDerivation {
          pname = "redqwen";
          version = "0.1.0";

          src = lib.fileset.toSource {
            root = ./.;
            fileset = ./src;
          };

          nativeBuildInputs = [
            pkgs.makeWrapper
            rp.rocm-toolchain
          ];

          buildInputs = [
            rp.clr
            rp.rocblas
            rp.hipblaslt
            rp.rocm-runtime
            rp.rocm-comgr
            rp.rocm-device-libs
          ];

          # Preserve explicit ROCm RUNPATH entries and avoid stripping GPU fatbin sections
          dontStrip = true;

          buildPhase = ''
            runHook preBuild

            mkdir -p build

            HIP_FLAGS=(
              -x hip -O3 -march=${cpuArch}
              --offload-arch=${gpuTarget}
              --rocm-path="${rp.clr}"
              --rocm-device-lib-path="${rp.rocm-device-libs}/amdgcn/bitcode"
              -I"${rp.clr}/include"
              -I"${rp.rocblas}/include"
            )

            CXX_FLAGS=(
              -O3 -std=c++17 -march=${cpuArch}
              -Wno-unused-result
              -I"${rp.clr}/include"
              -I"${rp.rocblas}/include"
              -D__HIP_PLATFORM_AMD__
            )

            "${rp.rocm-toolchain}/bin/clang++" "''${HIP_FLAGS[@]}" -c src/hip_kernels.hip -o build/hip_kernels.o &
            P1=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/gguf.cpp        -o build/gguf.o &
            P2=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/cpu_kernels.cpp -o build/cpu_kernels.o &
            P3=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/tokenizer.cpp   -o build/tokenizer.o &
            P4=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/sampler.cpp     -o build/sampler.o &
            P5=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/model.cpp       -o build/model.o &
            P6=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/generator.cpp   -o build/generator.o &
            P7=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/server.cpp      -o build/server.o &
            P8=$!
            "$CXX" "''${CXX_FLAGS[@]}" -c src/main.cpp        -o build/main.o &
            P9=$!
            wait $P1 $P2 $P3 $P4 $P5 $P6 $P7 $P8 $P9

            "${rp.rocm-toolchain}/bin/clang++" -O3 --hip-link \
              --offload-arch=${gpuTarget} \
              --rocm-path="${rp.clr}" \
              build/main.o \
              build/server.o \
              build/generator.o \
              build/model.o \
              build/hip_kernels.o \
              build/cpu_kernels.o \
              build/tokenizer.o \
              build/sampler.o \
              build/gguf.o \
              -L"${rp.clr}/lib" \
              -L"${rp.rocblas}/lib" \
              -lamdhip64 -lrocblas -lpthread \
              -Wl,-rpath,"${lib.makeLibraryPath [ rp.clr rp.rocblas rp.hipblaslt rp.rocm-runtime rp.rocm-comgr pkgs.stdenv.cc.cc.lib ]}" \
              -o build/redqwen

            runHook postBuild
          '';

          installPhase = ''
            runHook preInstall

            mkdir -p "$out/bin"
            install -m755 build/redqwen "$out/bin/redqwen"

            # Default to hipBLASLt for 4.5x faster FP16 prefill GEMMs (redqwen only invokes rocBLAS for B > 8)
            wrapProgram "$out/bin/redqwen" \
              --set-default ROCBLAS_USE_HIPBLASLT 1

            runHook postInstall
          '';

          meta = with lib; {
            description = "Specialized HIP (RDNA4) + Zen 5 AVX-512 inference engine for Qwen4-35B-A3B";
            platforms = [ "x86_64-linux" ];
            mainProgram = "redqwen";
          };
        };

      redqwen = mkRedqwen {};
    in {
      packages.${system} = {
        inherit redqwen;
        default = redqwen;
      };

      apps.${system} = {
        redqwen = {
          type = "app";
          program = "${redqwen}/bin/redqwen";
          meta = redqwen.meta;
        };
        default = self.apps.${system}.redqwen;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          rp.rocm-toolchain
          rp.clr
          rp.rocblas
          rp.hipblaslt
          rp.rocm-device-libs
          rp.rocm-runtime
          rp.rocm-comgr
          pkgs.curl
          pkgs.jq
        ];

        ROCM_CLR = "${rp.clr}";
        ROCM_ROCBLAS = "${rp.rocblas}";
        ROCM_ROCR = "${rp.rocm-runtime}";
        ROCM_COMGR = "${rp.rocm-comgr}";
        ROCM_DEVLIBS = "${rp.rocm-device-libs}";
        ROCM_TOOLCHAIN = "${rp.rocm-toolchain}";
        ROCBLAS_USE_HIPBLASLT = "1";

        shellHook = ''
          echo "[redqwen devShell] ROCm ${rp.clr.version} (gfx1201 + znver5)"
        '';
      };

      overlays.default = final: prev: {
        redqwen = self.packages.${prev.stdenv.hostPlatform.system}.redqwen;
      };
    };
}
