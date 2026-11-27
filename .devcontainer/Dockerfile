# DeepSeek-V4.1 gchip / gbox Open-Source ASIC DevContainer
# Multi-arch (arm64 Apple Silicon & amd64) image with:
#   - OpenROAD, OpenSTA, Yosys, KLayout, Verilator, Icarus Verilog, Magic, Netgen, GTKWave
#   - LibreLane (OpenLane 2), SiliconCompiler + lambdapdk (GT2N 2nm & ASAP7 7nm), cocotb
#   - Rust toolchain (cargo, rustc, clippy, rustfmt) for gc-sim, gc-golden, gc-gbox-host

ARG BASE_IMAGE=hpretl/iic-osic-tools:latest
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="gchip-gbox-asic-devcontainer" \
      org.opencontainers.image.description="Open-source ASIC EDA (OpenROAD, Yosys, LibreLane, KLayout, Verilator, GT2N/ASAP7) + Rust toolchain for DeepSeek-V4.1 gchip/gbox"

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    GC_VENV=/opt/gc-venv \
    LIBRELANE_NO_DOCKER=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1. Core build utilities, Python venv, and X11/headless KLayout runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      jq \
      libffi-dev \
      libssl-dev \
      ninja-build \
      pkg-config \
      python3-dev \
      python3-pip \
      python3-venv \
      ripgrep \
      sudo \
      tmux \
      xvfb \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Rust stable toolchain (for gc-types, gc-sim, gc-golden, gc-gbox-host)
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable \
    && /usr/local/cargo/bin/rustup component add rustfmt clippy \
    && chmod -R a+rX /usr/local/rustup /usr/local/cargo

# 3. Dedicated Python EDA venv: LibreLane, SiliconCompiler + lambdapdk (GT2N 2nm & ASAP7 7nm), cocotb, KLayout pya
RUN python3 -m venv "${GC_VENV}" \
    && "${GC_VENV}/bin/pip" install --no-cache-dir --upgrade pip setuptools wheel \
    && "${GC_VENV}/bin/pip" install --no-cache-dir \
         librelane \
         siliconcompiler \
         lambdapdk \
         cocotb \
         pytest \
         klayout \
    && chmod -R a+rX "${GC_VENV}"

# 4. Ensure non-root developer user exists with passwordless sudo (iic-osic-tools uses `designer` uid 1000)
ARG USERNAME=designer
RUN if ! id -u "${USERNAME}" >/dev/null 2>&1; then \
      useradd -m -s /bin/bash -u 1000 "${USERNAME}"; \
    fi \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}" \
    && chmod 0440 "/etc/sudoers.d/${USERNAME}"

# Expose IIC-OSIC tools + Rust + LibreLane/SiliconCompiler venv on default PATH
ENV PATH="${GC_VENV}/bin:/usr/local/cargo/bin:/foss/tools/bin:${PATH}"

COPY verify_env.sh /usr/local/bin/gc-verify-env
RUN chmod +x /usr/local/bin/gc-verify-env

USER ${USERNAME}
WORKDIR /workspaces/dsv41-asic

CMD ["/bin/bash"]
