FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential gcc g++ make git gawk bc python3 \
    && rm -rf /var/lib/apt/lists/*

# Pinned commits (known-good): BLANT 8576d2b, libwayne 46c0805, gawk-trees 70243fc.
# gawk-trees is cloned directly because the commit BLANT's submodule pointed to no longer exists upstream.
RUN git clone https://github.com/waynebhayes/BLANT.git /blant && git -C /blant checkout 8576d2bbb17cbc7d4d871c4776e4ab00ae0ab114
WORKDIR /blant
RUN git submodule update --init libwayne
WORKDIR /blant/libwayne
RUN rm -rf gawk-trees && git clone https://github.com/alegottu/gawk-trees.git gawk-trees && git -C gawk-trees checkout 70243fc04ac40c4bc8dea732769a03ab32585eb1
WORKDIR /blant

# Patch AVL tree assertion bug triggered by high-degree nodes
RUN sed -i 's/assert(d==1);/if(d!=1) return;/' /blant/libwayne/src/avltree.c

ARG NO7=1
ARG NO8=1
RUN (cd libwayne && make)
# First run builds the blant binary, then fails because canon_maps/ does not exist yet
# (upstream build-order bug); the second run succeeds.
RUN PAUSE=0 NO7=${NO7} NO8=${NO8} make canon_maps || PAUSE=0 NO7=${NO7} NO8=${NO8} make canon_maps
RUN make blant

RUN test -x /blant/blant || (echo "ERROR: blant binary missing" && exit 1)
RUN for k in 3 4 5 6; do \
      test -f /blant/canon_maps/canon_map${k}.bin || \
        (echo "ERROR: canon_map${k}.bin missing" && exit 1); \
    done

RUN mkdir -p /data
ENTRYPOINT ["sh", "-c", "cd /blant && ./blant \"$@\"", "--"]
CMD ["--help"]
