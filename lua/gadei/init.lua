----------------------------------------------------------------------
-- gadei - a package that provides simple api for gadei
----------------------------------------------------------------------

-- local os = require 'os'
-- local io = require 'io'
require 'torch'

gadei = {}

--------------------------------------------------------------------------------
-- load all functions from lnexus
--------------------------------------------------------------------------------
local _lgadei = require 'liblgadei'
-- import nexus packages directly
-- for k,v in pairs(_lnexus) do
--   nexus[k] = v
-- end

--------------------------------------------------------------------------------
-- create gadei functions
--------------------------------------------------------------------------------
function gadei.init(conf, lid)
  _lgadei.init(conf, lid)
end

function gadei.set_ci(ci)
   _lgadei.set_ci(ci)
end

function gadei.set_minibatchsize(mu)
   _lgadei.set_minibatchsize(mu)
end

function gadei.copy_in(t)
  _lgadei.copy_in(t:storage())
end

function gadei.copy_out(t)
  _lgadei.copy_out(t:storage())
end

function gadei.barrier()
  _lgadei.barrier()
end

function gadei.push(t)
  _lgadei.push(t:storage())
end

function gadei.pull(t)
  return _lgadei.pull(t:storage())
end

function gadei.get_which_epoch()
  return _lgadei.get_which_epoch()
 end

function gadei.reclaim()
   _lgadei.reclaim()
end

return gadei

