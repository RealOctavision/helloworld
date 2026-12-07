#!/bin/sh
set -eu
for name in baseline1500 buffer4096 cursor_only1500; do
  c++ -std=gnu++23 -O2 -DDEBUG_QUIC -I/source/include -I/source/src/plugins/process/common -I/probe/sources/$name /probe/harness.cpp /probe/sources/$name/quic_parser.cpp /source/src/plugins/process/common/tlsParser/tls_parser.cpp /source/src/core/utils.cpp -lcrypto -o /output/$name
 done
c++ --version > /output/compiler.txt
sha256sum /source/src/plugins/process/quic/src/quic_parser.cpp /source/src/plugins/process/quic/src/quic_parser.hpp /source/src/plugins/process/common/tlsParser/tls_parser.cpp /source/src/plugins/process/common/tlsParser/tls_parser.hpp /source/src/core/utils.cpp > /output/image_source_sha256.txt
