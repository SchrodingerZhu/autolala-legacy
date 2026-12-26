# OCI container image and rootfs builder for AutoLALA ASPLOS '27 Artifact Evaluation.
#
# Produces a layered OCI tarball via `pkgs.dockerTools.buildLayeredImage`
# (`nix build .#container && podman load < result`) and exposes `passthru.rootfs`
# so `container/Containerfile.ae` stages the exact same minimal runtime closure.
{
  pkgs,
  lib,
  repoRoot,
  autolala-bins,
  ae-runtime-env,
}:

let
  fontconfigFile = pkgs.makeFontsConf {
    fontDirectories = [ pkgs.dejavu_fonts ];
  };

  # Select only source scripts, MLIR kernels, C++ harnesses, templates, and READMEs,
  # excluding all generated data tables, figures, traces, SQLite databases, logs, and builds.
  assetFileset = lib.fileset.difference
    (lib.fileset.unions [
      (repoRoot + "/README.md")
      (repoRoot + "/scripts")
      (repoRoot + "/analyzer/misc")
      (repoRoot + "/new-data")
    ])
    (lib.fileset.unions [
      (lib.fileset.maybeMissing (repoRoot + "/new-data/tables"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/figures"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/cachegrind"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/dinero"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/predictions"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/validation"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/ablation"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/figures"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/tables"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/predictions"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/dinero"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/cachegrind"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/dinero12.log"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/associativity/run.log"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/cost/figures"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/cost/results"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/cost/build"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/cost/run.log"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/hwcounters/figures"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/hwcounters/results"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/hwcounters/build"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/parallel-hw/figures"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/parallel-hw/tables"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/parallel-hw/traces"))
      (lib.fileset.maybeMissing (repoRoot + "/new-data/parallel-hw/raw"))
      (lib.fileset.fileFilter (f:
        f.hasExt "db"
        || f.hasExt "sqlite"
        || f.hasExt "log"
        || f.hasExt "pyc"
      ) (repoRoot + "/new-data"))
      (lib.fileset.fileFilter (f: f.hasExt "pyc") (repoRoot + "/scripts"))
    ]);

  assetSrc = lib.fileset.toSource {
    root = repoRoot;
    fileset = assetFileset;
  };

  # Layout /opt/autolala with repo scripts, kernels, reference tables/figures,
  # and symlinks in /opt/autolala/target/release/* so legacy pipeline scripts
  # work verbatim without recompiling.
  autolalaAeAssets = pkgs.runCommand "autolala-ae-assets" { } ''
    mkdir -p "$out/opt/autolala/target/release"
    cp -a "${assetSrc}/." "$out/opt/autolala/"
    for bin in "${autolala-bins}"/bin/*; do
      ln -s "$bin" "$out/opt/autolala/target/release/$(basename "$bin")"
    done
  '';

  containerExtras = pkgs.runCommand "autolala-ae-container-extras" { } ''
    mkdir -p "$out/usr/local/bin" "$out/usr/bin" "$out/usr/share" "$out/etc/fonts"
    install -m 0755 "${repoRoot + "/container/entrypoint-ae.sh"}" "$out/usr/local/bin/entrypoint-ae.sh"
    ln -s "${pkgs.time}/bin/time" "$out/usr/bin/time"
    cp -rs --no-preserve=mode "${pkgs.ncurses}/share/terminfo" "$out/usr/share/terminfo"
    # kitty and Ghostty set TERM to names that the ncurses database does not have.
    for name in kitty ghostty; do
      ln -s "../''${name:0:1}/$name" "$out/usr/share/terminfo/x/xterm-$name"
    done
    ln -s "${fontconfigFile}" "$out/etc/fonts/fonts.conf"
  '';

  rootContents = [
    pkgs.dockerTools.usrBinEnv
    pkgs.dockerTools.caCertificates
    pkgs.dockerTools.fakeNss
    pkgs.tini
    ae-runtime-env
    autolala-bins
    autolalaAeAssets
    containerExtras
  ];

  # Merged rootfs derivation consumed by container/Containerfile.ae so both the
  # Nix buildLayeredImage output and the OCI Containerfile share a single source
  # of truth.
  containerRootfs = pkgs.symlinkJoin {
    name = "autolala-ae-rootfs";
    paths = rootContents;
  };
in
pkgs.dockerTools.buildLayeredImage {
  name = "autolala-ae";
  tag = "latest";
  maxLayers = 120;

  contents = rootContents;

  extraCommands = ''
    if [ -L var ]; then
      var_target="$(readlink -f var)"
      rm var
      mkdir -p var
      cp -a "$var_target/." var/
    fi
    chmod u+w var 2>/dev/null || true
    mkdir -p tmp var/tmp work
    chmod 1777 tmp var/tmp
    chmod 0777 work
  '';

  config = {
    # tini is process 1: it forwards signals and collects the helper processes that end late.
    Entrypoint = [ "/bin/tini" "--" "/usr/local/bin/entrypoint-ae.sh" ];
    Cmd = [ ];
    # No volume declaration: the entrypoint tells the user when /work is not mounted.
    WorkingDir = "/work";
    Env = [
      "AUTOLALA_AE_ROOT=/opt/autolala"
      "AUTOLALA_AE_WORK_DIR=/work"
      "LANG=C.UTF-8"
      "TERM=xterm-256color"
      "COLORTERM=truecolor"
      "SYMBOLICA_HIDE_BANNER=1"
      "PATH=/usr/local/bin:/bin:/usr/bin"
      "TERMINFO_DIRS=/usr/share/terminfo"
      "FONTCONFIG_FILE=/etc/fonts/fonts.conf"
      "MPLCONFIGDIR=/tmp/matplotlib"
      "XDG_CACHE_HOME=/tmp/.cache"
      "HOME=/work"
      "SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt"
      "ANALYZER=/bin/analyzer"
      "RUNNER=/bin/cachegrind-runner"
      "ASSOC_CONV=/bin/assoc-conv"
      "REPLAY=/bin/psample-replay"
      "DINERO=/bin/dineroIV"
    ];
    Labels = {
      "org.opencontainers.image.title" = "AutoLALA ASPLOS '27 Artifact Evaluation";
      "org.opencontainers.image.description" = "Self-contained multi-arch Nix-built artifact evaluation container for AutoLALA (ASPLOS '27)";
      "org.opencontainers.image.version" = "asplos27";
    };
  };

  passthru = {
    rootfs = containerRootfs;
    assets = autolalaAeAssets;
    fontconfig = fontconfigFile;
  };
}
