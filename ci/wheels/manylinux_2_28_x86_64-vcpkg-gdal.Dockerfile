FROM quay.io/pypa/manylinux_2_28_x86_64:2026.11.14-1

# Additional system dependencies:
# - vcpkg needs: curl zip unzip tar ninja
# - openssl needs IPC-Cmd and perl-core (https://github.com/microsoft/vcpkg/issues/24988, https://github.com/openssl/openssl/issues/28579)
# - libspatialite needs full autotools suite to build (autoconf autoconf-archive automake libtool)
RUN dnf -y install curl zip unzip tar ninja-build perl-core perl-IPC-Cmd autoconf autoconf-archive automake libtool && \
    dnf clean all && \
    rm -rf /var/cache/dnf

ARG VCPKG_GDAL_COMMIT
RUN git clone https://github.com/Microsoft/vcpkg.git /opt/vcpkg && \
    git -C /opt/vcpkg checkout ${VCPKG_GDAL_COMMIT}

ENV VCPKG_INSTALLATION_ROOT="/opt/vcpkg"
ENV PATH="${PATH}:/opt/vcpkg"

ENV VCPKG_DEFAULT_TRIPLET="x64-linux-dynamic-release"

# mkdir & touch -> workaround for https://github.com/microsoft/vcpkg/issues/27786
RUN bootstrap-vcpkg.sh && \
    mkdir -p /root/.vcpkg/ $HOME/.vcpkg && \
    touch /root/.vcpkg/vcpkg.path.txt $HOME/.vcpkg/vcpkg.path.txt && \
    vcpkg integrate install && \
    vcpkg integrate bash

COPY ci/wheels/custom-triplets/x64-linux-dynamic-release.cmake opt/vcpkg/custom-triplets/x64-linux-dynamic-release.cmake
COPY ci/wheels/vcpkg.json opt/vcpkg/

ENV LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/opt/vcpkg/installed/x64-linux-dynamic-release/lib"
RUN vcpkg install --overlay-triplets=opt/vcpkg/custom-triplets \
    --feature-flags="versions,manifests" \
    --x-manifest-root=opt/vcpkg \
    --x-install-root=opt/vcpkg/installed && \
    vcpkg list && \
    # remove build artifacts to reduce image size (we only need /opt/vcpkg/installed)
    rm -rf /opt/vcpkg/buildtrees /opt/vcpkg/packages /opt/vcpkg/downloads /root/.cache/vcpkg && \
    # the static libraries of the dependencies are linked into the shared libgdal
    # with the custom triplet, so they can be removed after installing
    rm -f /opt/vcpkg/installed/${VCPKG_DEFAULT_TRIPLET}/lib/*.a

# setting git safe directory is required for properly building wheels when
# git >= 2.35.3
RUN git config --global --add safe.directory "*"
