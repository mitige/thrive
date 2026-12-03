{
  description = "thrive — Full-Rust + Full-CUDA event-driven cognitive-evolutionary Rocket League framework (RTX 3060 SM 8.6, CUDA 13.5, Rune UI)";

  inputs = {
    nixpkgs.url = "nixpkgs";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      cuda = pkgs.cudaPackages_13_5;
      cudaLibs = [
        cuda.cuda_nvrtc.lib
        cuda.libcublas.lib
        cuda.cudnn.lib
        cuda.cuda_cudart
        cuda.libcurand.lib
      ];
      uiRuntimeLibs = with pkgs; [
        vulkan-loader
        wayland
        libxkbcommon
        libx11
        libxcursor
        libxi
        libxrandr
        alsa-lib
        libGL
      ];
      allRuntimeLibs = cudaLibs ++ uiRuntimeLibs;
      runtimeLibPath = pkgs.lib.strings.makeLibraryPath allRuntimeLibs;

      runeNarHash = "sha256-do9RJ6UR5eK0tqTkC3kYB6hr3xX/NuNkqp1GWj6lrt8=";
      runeOutputHashes = {
        "accesskit_atspi_common-0.21.1" = runeNarHash;
        "accesskit_macos-0.27.2" = runeNarHash;
        "accesskit_windows-0.35.2" = runeNarHash;
        "naga-30.0.1" = runeNarHash;
        "parley_engine-0.12.0" = runeNarHash;
        "rune-0.0.1" = runeNarHash;
        "rune-core-0.0.1" = runeNarHash;
        "rune-edit-0.0.1" = runeNarHash;
        "rune-gpu-0.0.1" = runeNarHash;
        "rune-image-0.0.1" = runeNarHash;
        "rune-media-0.0.1" = runeNarHash;
        "rune-motion-0.1.0" = runeNarHash;
        "rune-spell-0.0.1" = runeNarHash;
        "rune-staging-0.0.1" = runeNarHash;
        "rune-taffy-0.0.1" = runeNarHash;
        "rune-text-0.0.1" = runeNarHash;
        "rune-tiny-skia-path-0.11.4" = runeNarHash;
        "sctk-adwaita-0.10.1" = runeNarHash;
        "wgpu-hal-30.0.1" = runeNarHash;
        "winit-0.30.13" = runeNarHash;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "thrive-cuda135-rune-rust";
        packages = [
          pkgs.rustc
          pkgs.cargo
          pkgs.lld
          pkgs.git
          pkgs.pkg-config
        ] ++ [
          cuda.cuda_nvrtc
          cuda.cuda_cudart
          cuda.cuda_crt
          cuda.libcublas
          cuda.cudnn
          cuda.cccl
          cuda.nvtx
        ] ++ uiRuntimeLibs;

        env = {
          CUDARC_CUDA_VERSION = "13040";
          CUBLAS_WORKSPACE_CONFIG = ":4096:8";
          VK_ICD_FILENAMES = "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json";
          LD_LIBRARY_PATH = "/run/opengl-driver/lib:${runtimeLibPath}";
        };

        shellHook = ''
          export NIX_LDFLAGS="$(printf '%s' "$NIX_LDFLAGS" | sed -E 's|-rpath .*outputs/out/lib||')"
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${runtimeLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export CUDARC_CUDA_VERSION="13040"
          export CUBLAS_WORKSPACE_CONFIG=":4096:8"
          export VK_ICD_FILENAMES="/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json"
        '';
      };

      # Hermetic source tree excluding build artifacts and checkpoints.
      thriveSrc = pkgs.lib.cleanSourceWith {
        name = "thrive-src";
        src = ./.;
        filter = path: _type:
          let
            base = baseNameOf path;
            excluded = base == "target" || base == ".git" || base == "checkpoints"
              || pkgs.lib.hasSuffix ".rlr" base || pkgs.lib.hasSuffix ".log" base;
          in
          !excluded;
      };

      # Hermetic cargo vendor dir with the `rune-text` relative font-asset symlink fix.
      thriveCargoDeps =
        let
          flat = pkgs.rustPlatform.importCargoLock {
            lockFile = ./Cargo.lock;
            outputHashes = runeOutputHashes;
          };
        in
        pkgs.runCommand "cargo-vendor-dir" { } ''
          cp -r --no-preserve=mode ${flat} $out
          ln -s ${flat}/rune-0.0.1 $out/rune
        '';

      packages.${system}.default = pkgs.rustPlatform.buildRustPackage {
        pname = "thrive";
        version = "0.1.0";
        src = self.thriveSrc;
        cargoDeps = self.thriveCargoDeps;
        nativeBuildInputs = [ pkgs.makeWrapper pkgs.pkg-config ];
        buildInputs = allRuntimeLibs;
        env = {
          CUDARC_CUDA_VERSION = "13040";
          CUBLAS_WORKSPACE_CONFIG = ":4096:8";
        };
        postInstall = ''
          for bin in $out/bin/thrive $out/bin/thrive-ui; do
            if [ -f "$bin" ]; then
              wrapProgram "$bin" \
                --set-default VK_ICD_FILENAMES "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json" \
                --set-default CUBLAS_WORKSPACE_CONFIG ":4096:8" \
                --prefix LD_LIBRARY_PATH : "/run/opengl-driver/lib:${runtimeLibPath}"
            fi
          done
        '';
      };
    };
}
