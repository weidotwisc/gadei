---- Worker implementation for shared memory NLC training parallelization -------
require("ps_test")
require("torch")

function initWorker(id)
   
  io.stdout:write("worker ", id, " init\n")
  io.flush()
  --w_weights = torch.FloatTensor(getModelElemNum(),1):fill(0)
  --w_grad = torch.FloatTensor(getModelElemNum(),1):fill(1)
  --cutorch.setDevice(id+1)
  if(getPlatform() == 1) then
     require("cutorch")
     require("cunn")
  		   w_weights = torch.CudaTensor(getModelElemNum(),1):fill(0)
  		   io.stdout:write("w_weights device id:", w_weights:getDevice(), "\n")
  		   io.flush()
  		   w_grad = torch.CudaTensor(getModelElemNum(),1):fill(1)
  		   io.stdout:write("w_grad device id:", w_grad:getDevice(), "\n")
  		   io.flush()
  else
	w_weights = torch.FloatTensor(getModelElemNum(),1):fill(0)
	io.stdout:write("w_weights id:", id, "\n")
  	io.flush()
	w_grad = torch.FloatTensor(getModelElemNum(),1):fill(1)
	io.stdout:write("w_grad id:", id, "\n")
  	io.flush()
  end
  
end



-- heavy lifting work back prop to get gradients, assuming the weights are already copied locally
-- @return storage pointer 
function calFloatGradientsStorage()
  return w_grad:storage()
end

-- @return storage of the weights, i.e., parameters:storage() 
function getFloatWeightsStorage()
  return w_weights:storage()
end

-- @return storage pointer 
function calCudaGradientsStorage()
  return w_grad:storage()
end

-- @return storage of the weights, i.e., parameters:storage() 
function getCudaWeightsStorage()
  return w_weights:storage()
end


