FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb
RUN apt-get update \
    && apt-get install -y --no-install-recommends libc++1-14 libc++abi1-14 libunwind-14 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
