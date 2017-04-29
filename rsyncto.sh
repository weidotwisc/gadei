#!/bin/bash
SRCDIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
DSTHOST=weiz@digits01.watson.ibm.com
DSTDIR=/raid/weiz/gadei_ibm
echo $SRCDIR
rsync -avz $SRCDIR/  --exclude-from $SRCDIR/exclude-list.txt ${DSTHOST}:${DSTDIR} ## --delete

