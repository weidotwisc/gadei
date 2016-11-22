package = "gadei-optim"
version = "1.0.0-0"

source = {
   url = "",
}

description = {
   summary = "An optimization library for Torch with gadei.",
   detailed = [[
This package contains several optimization routines for Torch, and the parameter synchronization is integrated with gadei.   
  ]],
   homepage = "",
   license = "BSD"
}

dependencies = {
   "torch >= 7.0",
}

build = {
   type = "command",
   build_command = [[
cmake -E make_directory build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(LUA_BINDIR)/.." -DCMAKE_INSTALL_PREFIX="$(PREFIX)" && $(MAKE)
   ]],
   install_command = "cd build && $(MAKE) install"
}
