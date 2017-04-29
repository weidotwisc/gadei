#!/bin/bash
DSTDIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
SRCHOST=weiz@digits01.watson.ibm.com
SRCDIR=/raid/weiz/gadei_ibm
echo $SRCDIR
rsync -avz $SRCHOST:$SRCDIR/  --exclude-from $DSTDIR/exclude-list.txt ${DSTDIR} ##--delete
