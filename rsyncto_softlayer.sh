#!/bin/bash
SRCDIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
DSTHOST=root@10.143.47.228
DSTDIR=/mnt/DALGFS01/gadei_ibm
echo $SRCDIR
rsync -avz $SRCDIR/  --exclude-from $SRCDIR/exclude-list.txt ${DSTHOST}:${DSTDIR} ## --delete

