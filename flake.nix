{
  description = "AutoLALA — automatic loop asymptotic locality analysis (ASPLOS '27 AE)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];

      perSystem = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ rust-overlay.overlays.default ];
          };
          lib = pkgs.lib;
          isLinux = pkgs.stdenv.hostPlatform.isLinux;
          llvmPkgs = pkgs.llvmPackages_22;

          # mlir-sys/tblgen expect a single prefix containing llvm-config,
          # the LLVM/MLIR libraries, and headers.
          mlirPrefix = pkgs.symlinkJoin {
            name = "mlir-llvm-22";
            paths = [
              llvmPkgs.mlir
              llvmPkgs.mlir.dev
              llvmPkgs.libllvm
              llvmPkgs.libllvm.lib
              llvmPkgs.libllvm.dev
            ];
            # llvm-config reports the store paths of the split llvm outputs,
            # which lack the MLIR headers/libs; rewrite them to this joined
            # prefix so mlir-sys/raffine/tblgen find everything in one place.
            postBuild = ''
              rm "$out/bin/llvm-config"
              cat > "$out/bin/llvm-config" <<EOF
              #!${pkgs.runtimeShell}
              set -o pipefail
              ${llvmPkgs.libllvm.dev}/bin/llvm-config "\$@" | sed -e "s|${llvmPkgs.libllvm.dev}|$out|g" -e "s|${llvmPkgs.libllvm.lib}|$out|g"
              EOF
              sed -i 's/^ *//' "$out/bin/llvm-config"
              chmod +x "$out/bin/llvm-config"
            '';
          };

          # barvinok-sys reads these prefixes on macOS instead of the
          # compiler's default search paths.
          gmpPrefix = pkgs.symlinkJoin {
            name = "gmp-joined";
            paths = [ pkgs.gmp pkgs.gmp.dev ];
          };

          toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain;

          rustPlatform = pkgs.makeRustPlatform {
            cargo = toolchain;
            rustc = toolchain;
          };

          # barvinok-rs declares recursive git://repo.or.cz/ submodules pinned
          # to unadvertised commits; repo.or.cz rejects shallow submodule
          # fetches for those commits and git:// fails behind restrictive
          # firewalls. Rewrite repo.or.cz to HTTPS and use a non-shallow clone
          # (stripping .git afterwards so the fixed-output hash is reproducible).
          repoOrCzGitConfig = pkgs.writeText "gitconfig-repo-or-cz" ''
            [url "https://repo.or.cz/"]
              insteadOf = git://repo.or.cz/
          '';

          fetchgitForCargo = args:
            pkgs.fetchgit (args // lib.optionalAttrs (lib.hasInfix "barvinok-rs" (args.url or "")) {
              deepClone = true;
              leaveDotGit = false;
              fetchSubmodules = true;
              gitConfigFile = repoOrCzGitConfig;
            });

          importCargoLock = rustPlatform.importCargoLock.override {
            fetchgit = fetchgitForCargo;
          };

          # Dinero IV (Edler & Hill, 1998), the trace-driven cache simulator
          # used as the second simulation baseline in new-data/. The 1998
          # autoconf script and K&R-era sources predate C99, so implicit
          # int / implicit declarations must be demoted from errors.
          dineroIV = pkgs.stdenv.mkDerivation {
            pname = "dineroIV";
            version = "7";
            src = pkgs.fetchurl {
              urls = [
                "ftp://ftp.cs.wisc.edu/markhill/DineroIV/d4-7.tar.gz"
                "https://github.com/danluu/dineroIV/raw/master/d4-7.tar.gz"
              ];
              hash = "sha256-e2UYI8j+su52F75Vkd8V+cmSZbiA5KmcmMM/XYtHqDc=";
            };
            # D4_NUMSETS=<n> overrides the derived set count (exact 12-way
            # simulation; Dinero's set index is a modulo, only the size
            # option insists on a power of two).
            patches = [ ./nix/dineroIV-numsets.patch ];
            env.CFLAGS = "-O3 -std=gnu89 -Wno-implicit-function-declaration -Wno-implicit-int";
            configureFlags = [ "--host=${pkgs.stdenv.hostPlatform.config}" ];
            buildFlags = [ "dineroIV" ];
            installPhase = ''
              mkdir -p $out/bin
              cp dineroIV $out/bin/
              install -Dm644 COPYRIGHT -t $out/share/doc/dineroIV
            '';
          };

          # Plotting / summarizing environment for new-data/ scripts.
          pythonEnv = pkgs.python3.withPackages (ps: with ps; [
            numpy
            pandas
            matplotlib
            scipy
            jinja2
          ]);

          # Optional Linux tools guarded so aarch64-darwin evaluates cleanly.
          valgrindPkg = lib.optionals (isLinux && !(pkgs.valgrind.meta.broken or false)) [
            pkgs.valgrind
          ];

          perfPkg =
            let
              candidate =
                if pkgs ? perf then pkgs.perf
                else if pkgs ? linuxPackages && pkgs.linuxPackages ? perf then pkgs.linuxPackages.perf
                else null;
            in
            lib.optionals (isLinux && candidate != null) [ candidate ];

          # Runtime environment bundling all simulators, compilers, plotting
          # tools, shell utilities, and shared libraries needed by the AE suite.
          ae-runtime-env = pkgs.buildEnv {
            name = "autolala-ae-runtime-env";
            ignoreCollisions = true;
            pathsToLink = [ "/bin" "/lib" "/share" ];
            paths = with pkgs; [
              dineroIV
              llvmPkgs.clang
              pythonEnv
              bashInteractive
              coreutils
              gawk
              gnused
              findutils
              gnugrep
              sqlite
              ncurses
              util-linux
              time
              which
              procps
              # Shared runtime libraries
              gmp
              mpfr
              libmpc
              ntl
              zlib
              zstd
              libxml2
              libffi
              fontconfig
              freetype
              stdenv.cc.cc.lib
              llvmPkgs.libllvm.lib
              llvmPkgs.mlir
            ]
            ++ valgrindPkg
            # `hwcounters` reads the counters of an Arm Cortex-X925.
            ++ lib.optionals pkgs.stdenv.hostPlatform.isAarch64 perfPkg;
          };

          commonBuildEnv = {
            MLIR_SYS_220_PREFIX = "${mlirPrefix}";
            TABLEGEN_220_PREFIX = "${mlirPrefix}";
            GMP_PREFIX = "${gmpPrefix}";
            NTL_PREFIX = "${pkgs.ntl}";
            LIBCLANG_PATH = "${llvmPkgs.libclang.lib}/lib";
            SYMBOLICA_HIDE_BANNER = "1";
            BINDGEN_EXTRA_CLANG_ARGS = builtins.concatStringsSep " " (
              [
                "-isystem ${llvmPkgs.libclang.lib}/lib/clang/${lib.versions.major llvmPkgs.libclang.version}/include"
              ]
              ++ lib.optionals isLinux [
                "-isystem ${pkgs.stdenv.cc.libc.dev}/include"
              ]
              ++ [
                "-I${pkgs.gmp.dev}/include"
                "-I${pkgs.ntl}/include"
              ]
            );
          };

          commonBuildLibs = with pkgs; [
            gmp
            mpfr
            libmpc
            ntl
            fontconfig
            freetype
            zlib
            zstd
            ncurses
            libxml2
            libffi
          ];

          # Filter only the Rust workspace sources so editing docs, plots, or
          # container files does not invalidate the Rust build cache.
          workspaceSrc = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.difference
              (lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./rust-toolchain
                ./.cargo
                ./raffine
                ./analyzer
                ./denning
                ./cachegrind-runner
                ./mrc
                ./assoc-conv
                ./parallel-sampler
                (lib.fileset.maybeMissing ./ae-wizard)
              ])
              (lib.fileset.maybeMissing ./analyzer/misc);
          };

          # Workspace binaries: analyzer, cachegrind-runner, assoc-conv, mrc,
          # psample, psample-replay, and autolala-ae.
          autolala-bins = rustPlatform.buildRustPackage {
            pname = "autolala-bins";
            version = "0.1.0";
            src = workspaceSrc;

            # Pinned git dependency hashes for Cargo.lock:
            # - barvinok-rs (with recursive repo.or.cz submodules via HTTPS deepClone)
            # - palc
            cargoDeps = importCargoLock {
              lockFile = ./Cargo.lock;
              outputHashes = {
                "barvinok-0.1.0-alpha.1" = "sha256-yqxK+EUIjusV1THSxl0ypktmEWo+Aiu5WAIEiwN+IJE=";
                "palc-0.0.2" = "sha256-TYQ4/20ET5EbFztkMDOYM+UFCUYpTGUlUz3z9JXEtdE=";
              };
            };

            # glibc's _FORTIFY_SOURCE emits a -Werror'd #warning in -O0
            # builds (tblgen's C++ shim, build scripts).
            hardeningDisable = [ "fortify" ];

            nativeBuildInputs = with pkgs; [
              lld_22
              pkg-config
              llvmPkgs.clang
              autoconf
              automake
              libtool
              m4
              gnumake
              bison
              flex
              perl
            ] ++ lib.optionals isLinux [ pkgs.autoPatchelfHook ];

            buildInputs = commonBuildLibs ++ [ pkgs.stdenv.cc.cc.lib ];

            env = commonBuildEnv;

            # barvinok's build.rs reads `../barvinok-sys/barvinok/...` assuming
            # an unversioned git workspace sibling, whereas importCargoLock
            # vendors workspace members under `barvinok-sys-<version>`.
            preBuild = ''
              vendor_dir="''${cargoDepsCopy:-../cargo-vendor-dir}"
              for d in "$vendor_dir"/barvinok-sys-*; do
                if [ -d "$d" ] && [ ! -e "$vendor_dir/barvinok-sys" ]; then
                  ln -s "$(basename "$d")" "$vendor_dir/barvinok-sys"
                fi
              done
            '';

            cargoBuildFlags = [
              "-p" "analyzer"
              "-p" "cachegrind-runner"
              "-p" "assoc-conv"
              "-p" "mrc"
              "-p" "parallel-sampler"
              "-p" "ae-wizard"
            ];

            # Integration tests invoke clang++/valgrind and Symbolica; run
            # tests interactively inside `nix develop`.
            doCheck = false;

            meta = {
              description = "AutoLALA symbolic cache analysis suite and ASPLOS '27 AE wizard binaries";
              license = with lib.licenses; [ mit asl20 ];
              mainProgram = "autolala-ae";
            };
          };

          # Self-contained wrapper so `nix run .#autolala-ae` works outside
          # `nix develop` with all runtime tools on PATH.
          autolala-ae = pkgs.symlinkJoin {
            name = "autolala-ae";
            paths = [ autolala-bins ];
            nativeBuildInputs = [ pkgs.makeWrapper ];
            postBuild = ''
              wrapProgram "$out/bin/autolala-ae" \
                --prefix PATH : "${lib.makeBinPath [ autolala-bins ae-runtime-env ]}" \
                --set-default SYMBOLICA_HIDE_BANNER 1
            '';
            meta = {
              description = "AutoLALA ASPLOS '27 Artifact Evaluation interactive wizard & CLI";
              license = with lib.licenses; [ mit asl20 ];
              mainProgram = "autolala-ae";
            };
          };

          # Everything that the build of AutoLALA uses, without its source code
          # and the Rust crates. The image `autolala-ae-tools` contains it.
          build-tools = pkgs.linkFarm "autolala-build-tools" {
            build = (autolala-bins.overrideAttrs {
              src = pkgs.emptyDirectory;
              cargoDeps = pkgs.emptyDirectory;
            }).inputDerivation;
            mlir = mlirPrefix;
            gmp = gmpPrefix;
            runtime = ae-runtime-env;
          };

          linuxPackages = lib.optionalAttrs isLinux {
            container = import ./nix/container.nix {
              inherit pkgs lib autolala-bins ae-runtime-env;
              repoRoot = ./.;
            };
          };
        in
        {
          packages = {
            inherit dineroIV pythonEnv ae-runtime-env build-tools autolala-bins autolala-ae;
            default = autolala-ae;
          } // linuxPackages;

          devShells = {
            default = pkgs.mkShell {
              passthru = { inherit dineroIV pythonEnv ae-runtime-env; };
              # glibc's _FORTIFY_SOURCE emits a -Werror'd #warning in -O0
              # builds (tblgen's C++ shim, debug-profile build scripts).
              hardeningDisable = [ "fortify" ];

              nativeBuildInputs = with pkgs; [
                toolchain
                lld_22
                pkg-config
                # cachegrind-runner shells out to clang++ and valgrind
                llvmPkgs.clang
                # new-data/ pipeline: Dinero IV cross-check, plots, summary, SQLite checkpoints
                dineroIV
                pythonEnv
                sqlite
                # autotools stack for the vendored barvinok/isl build
                autoconf
                automake
                libtool
                m4
                gnumake
                bison
                flex
              ] ++ valgrindPkg ++ perfPkg;

              buildInputs = commonBuildLibs;

              env = commonBuildEnv;

              # If the host routes rustc through sccache with distributed
              # compilation, force rustc jobs local: proc macros (melior-macro)
              # link nix-store MLIR libs that remote build servers can't load.
              # A private daemon with a dist-free config keeps the remote
              # cache (env-configured) working. No-op on hosts without sccache.
              shellHook = ''
                case "''${RUSTC_WRAPPER:-}" in
                  *sccache*)
                    export SCCACHE_CONF=${pkgs.writeText "sccache-no-dist.toml" ""}
                    export SCCACHE_SERVER_PORT=''${SCCACHE_SERVER_PORT:-4227}
                    ;;
                esac
              '';
            };
          };
        });
    in
    {
      packages = nixpkgs.lib.genAttrs systems (s: perSystem.${s}.packages);
      devShells = nixpkgs.lib.genAttrs systems (s: perSystem.${s}.devShells);
    };
}
