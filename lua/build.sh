cmake -E make_directory build && cd build && cmake .. && make
mkdir -p $GADEI_HOME/lua/gadei
cp $GADEI_HOME/lua/init.lua $GADEI_HOME/lua/gadei
cp $GADEI_HOME/lua/build/liblgadei.so $GADEI_HOME/lua/gadei
