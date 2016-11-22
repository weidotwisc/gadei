-- Interface for shared memory NLC training parallelization  
require "torch"
------------------------ Initialization related ---------------------

function init()
  print(" ps init ")
  io.flush()
  weights = torch.FloatTensor(getModelElemNum(),1):fill(0)
  grad = torch.FloatTensor(getModelElemNum(),1):fill(0)
end

--
--@return return how many epochs to run, in the view of parameter server
--
function getNumEpochs()
  return 1
end

-- @return minibatch size
function getMBSize()
   return 1
end

function getTrainingSampleNum()
  return 2500
end

-- @return total number of server update times needed
function getTotalUpdateTimes()
    return getNumEpochs()*getTrainingSampleNum()/getMBSize()
end

-- @return model size in Bytes
function getModelSize()
   return (2E6+1)*4
end

-- @return model number of parameters
function getModelElemNum()
   return (2E6+1)
end

-- @return platform info, 0: CPU, 1: GPU
function getPlatform()
  return 0
end

------------------------- Training Related -------------------------------------------


-- @return param's storage i.e. parameters:storage()
function getFloatWeightsStorage()
  return weights:storage()
end

-- @return gradient's storage i.e. gradients:storage()
function getFloatGradStorage()
	return grad:storage();
end

-- apply gradients to the weights, assuming the gradients are already copied here
function applyGrad()
  weights:add(grad);
end

--print (getTotalUpdateTimes())
