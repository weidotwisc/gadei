---- Worker implementation for shared memory NLC training parallelization -------
require("ps_ipc")
require("torch")
--require("optim")
optim={}
if(getPlatform() == 1) then
  require("cutorch")
  require("cunn")
else
  require("nn")
end


fbok,_ = pcall(require, 'fbcunn')
if fbok then
   require 'fbcunn'
end
cudnnok,_ = pcall(require, 'cudnn')
if cudnnok then
   require 'cudnn'
   cudnn.fastest = true
   cudnn.benchmark = true
   cudnn.verbose = true
end

if opt.usefbcunn == false then
  fbok = false
elseif opt.usefbcunn == true and fbok == true then
  fbok = true
else
  print("Error: fbcunn is not available to use.")
  fbok = false
end


if opt.usecudnn == false then
  cudnnok = false
elseif opt.usecudnn == true and cudnnok == true then
  cudnnok = true
else
  print("Error: cudnn is not available to use.")
  cudnnok = false
end



function initWorker(id, deviceID)
  opt.rank = id
  io.stdout:write("worker ", id, " init\n")
  io.flush()
  torch.setnumthreads(1)
  torch.manualSeed(1)
  math.randomseed(id+1)
  if(getPlatform() == 1) then
     cutorch.manualSeed(1)
     cutorch.setDevice(deviceID+1) -- modified on 2016-05-25, support speicify device ID
  end
  shuffle = nil
  --w_weights = torch.FloatTensor(getModelElemNum(),1):fill(0)
  --w_grad = torch.FloatTensor(getModelElemNum(),1):fill(1)
  
  if(getPlatform() == 1) then
    opt.type = 'cuda'
    torch.setdefaulttensortype('torch.CudaTensor')
  else
    opt.type = 'float'
    torch.setdefaulttensortype('torch.FloatTensor')
  end



  mapWordIdx2Vector = torch.Tensor()
  mapWordStr2WordIdx = {}
  mapWordIdx2WordStr = {}
  trainDataSet = {}
  validDataSet = {}
  testDataSet = {}
  trainDataTensor = torch.Tensor()
  trainDataTensor_y = torch.Tensor()
  trainDataTensor_y_2 = {}
  validDataTensor = torch.Tensor()
  validDataTensor_y = {}
  testDataTensor = torch.Tensor()
  testDataTensor_y = {}
  dofile('prepareData.lua')

  if(opt.type == 'cuda') then
     trainDataTensor =  trainDataTensor:cuda()
     trainDataTensor_y =  trainDataTensor_y:cuda()
     validDataTensor = validDataTensor:cuda()
     testDataTensor = testDataTensor:cuda()
  end


  model = nn.Sequential()
  model:add(nn.LookupTable(mapWordIdx2Vector:size()[1], opt.embeddingDim))
  model:add(nn.View(opt.batchSize*trainDataTensor:size()[2], opt.embeddingDim))
  model:add(nn.Linear(opt.embeddingDim, opt.wordHiddenDim))
  model:add(nn.View(opt.batchSize, trainDataTensor:size()[2], opt.wordHiddenDim))
  model:add(nn.Tanh())
  if cudnnok then
    model:add(cudnn.TemporalConvolution(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  elseif fbok then
    model:add(nn.TemporalConvolutionFB(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  else
    model:add(nn.TemporalConvolution(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  end

  model:add(nn.Max(2))
  model:add(nn.Tanh())
  model:add(nn.Linear(opt.numFilters, opt.hiddenDim))
  model:add(nn.Tanh())
  model:add(nn.Linear(opt.hiddenDim, opt.numLabels))
  model:add(nn.LogSoftMax())
  criterion = nn.ClassNLLCriterion()

  model:get(1).weight:copy(mapWordIdx2Vector)

  model_test = nn.Sequential()
  model_test:add(nn.LookupTable(mapWordIdx2Vector:size()[1], opt.embeddingDim))
  model_test:add(nn.View(opt.batchSizeTest*validDataTensor:size()[2], opt.embeddingDim))
  model_test:add(nn.Linear(opt.embeddingDim, opt.wordHiddenDim))
  model_test:add(nn.View(opt.batchSizeTest, validDataTensor:size()[2], opt.wordHiddenDim))
  model_test:add(nn.Tanh())
  if cudnnok then
    model_test:add(cudnn.TemporalConvolution(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  elseif fbok then
    model_test:add(nn.TemporalConvolutionFB(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  else
    model_test:add(nn.TemporalConvolution(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  end
  model_test:add(nn.Max(2))
  model_test:add(nn.Tanh())
  model_test:add(nn.Linear(opt.numFilters, opt.hiddenDim))
  model_test:add(nn.Tanh())
  model_test:add(nn.Linear(opt.hiddenDim, opt.numLabels))
  model_test:add(nn.LogSoftMax())

  model_test:get(1).weight = model:get(1).weight
  model_test:get(3).weight = model:get(3).weight
  model_test:get(3).bias = model:get(3).bias
  model_test:get(6).weight = model:get(6).weight
  model_test:get(6).bias = model:get(6).bias
  model_test:get(9).weight = model:get(9).weight
  model_test:get(9).bias = model:get(9).bias
  model_test:get(11).weight = model:get(11).weight
  model_test:get(11).bias = model:get(11).bias

  if opt.type == 'cuda' then
    model:cuda()
    criterion:cuda()
    model_test:cuda()
    model_test:get(1).weight = model:get(1).weight
    model_test:get(3).weight = model:get(3).weight
    model_test:get(3).bias = model:get(3).bias
    model_test:get(6).weight = model:get(6).weight
    model_test:get(6).bias = model:get(6).bias
    model_test:get(9).weight = model:get(9).weight
    model_test:get(9).bias = model:get(9).bias
    model_test:get(11).weight = model:get(11).weight
    model_test:get(11).bias = model:get(11).bias
  end
  if model then
    parameters,gradParameters = model:getParameters()
    parametersClone = parameters:clone()
    if(opt.type == 'cuda') then
      io.stdout:write("parameters device id:", parameters:getDevice(), "\n")
      io.flush()
      io.stdout:write("gradParameters device id:", gradParameters:getDevice(), "\n")
      io.flush()
    else
      io.stdout:write("parameters id:", id, "\n")
      io.flush()
      io.stdout:write("gradParameters id:", id, "\n")
      io.flush()
    end
  end
  
  if conf.rank == 0 then
    print(model)
    print(criterion)
    print("param num of elems: ",parameters:size()[1], " Mbytes: ", parameters:size()[1]*4/1e6)
  end
  print("param num of elems: ",parameters:size()[1], " Mbytes: ", parameters:size()[1]*4/1e6)
  opti = nil
  state = {}
  if opt.optimization == 'downpour' then
    opti = optim.downpour
    state.optconf = {
      lr = opt.learningRate,
      lrd = opt.weightDecay,
      pclient = pc,
      su = opt.commperiod
    }
  elseif opt.optimization == 'eamsgd' then
    opti = optim.eamsgd
    state.optconf = {
      lr = opt.learningRate,
      lrd = opt.weightDecay,
      pclient = pc,
      su = opt.commperiod,
      mva = opt.movingrate,
      mom = opt.momentum
    }
  elseif opt.optimization == 'rmsprop' then
    opti = optim.rmsprop
    state.optconf = {
      mode = opt.modeRMSProp,
      decay = opt.decayRMSProp,
      lr = opt.lrRMSProp,
      momentum = opt.momentumRMSProp,
      epsilon = opt.epsilonRMSProp,
      pclient = pc,
      su = opt.commperiod
    }
  else
    error('unknown optimization method')
  end
  
  model:training()
  shuffle = torch.ones(trainDataTensor:size()[1]/opt.batchSize)
end

function shuffleTrain()
  local batches = trainDataTensor:size()[1]/opt.batchSize
  local bs = opt.batchSize
  
  if batches > 1 then
    for i = 1,batches do
      shuffle[i] = i
    end
    for i = batches,2,-1 do
      local j = math.random(1,i)
      local temp = shuffle[i]
      shuffle[i] = shuffle[j]
      shuffle[j] = temp
    end
  end
end

t=0
-- heavy lifting work back prop to get gradients, assuming the weights are already copied locally
-- @return storage pointer 
function calFloatGradientsStorage()
  --return gradParameters:storage()
  local batches = trainDataTensor:size()[1]/opt.batchSize
  local bs = opt.batchSize

  t = (t) % ( batches) + 1
  if t == 1 then
      shuffleTrain()
  end

  local cost =  0
  local begin = (shuffle[t] - 1)*bs + 1
  local input = trainDataTensor:narrow(1, begin , bs)
  local target = trainDataTensor_y:narrow(1, begin , bs)

  feval = function(x)
    if x ~= parameters then
      parameters:copy(x)
    end

    gradParameters:zero()
    local f = 0
    local output = model:forward(input)
    f = criterion:forward(output, target)
    local df_do = criterion:backward(output, target)
    model:backward(input, df_do)
   

    if opt.L1reg ~= 0 then
      local norm, sign = torch.norm, torch.sign
      f = f + opt.L1reg * norm(parameters,1)
      gradParameters:add( sign(parameters):mul(opt.L1reg) )
    end
    if opt.L2reg ~= 0 then
      local norm, sign = torch.norm, torch.sign
      f = f + opt.L2reg * norm(parameters,2)^2/2
      parametersClone:copy(parameters)
      gradParameters:add( parametersClone:mul(opt.L2reg) )
    end
    --  gradParameters:clamp(-opt.gradClip, opt.gradClip)

    return f,gradParameters
  end
  
  local fx,dfdx = feval(parameters)
  dfdx:mul(-state.optconf.lr)

  cost = cost + fx
  model:get(1).weight:narrow(1,1,2):fill(0)

  return gradParameters:storage()
end

-- @return storage of the weights, i.e., parameters:storage() 
function getFloatWeightsStorage()
  return parameters:storage()
end


-- @return storage pointer 
function calCudaGradientsStorage()
  local batches = trainDataTensor:size()[1]/opt.batchSize
  local bs = opt.batchSize

  t = (t) % ( batches) + 1
  if t == 1 then
      shuffleTrain()
  end
  local cost =  0
  local begin = (shuffle[t] - 1)*bs + 1
  local input = trainDataTensor:narrow(1, begin , bs)
  local target = trainDataTensor_y:narrow(1, begin , bs)
  
  feval = function(x)
    if x ~= parameters then
      parameters:copy(x)
    end

    gradParameters:zero()
    local f = 0
    local output = model:forward(input)
    f = criterion:forward(output, target)
    local df_do = criterion:backward(output, target)
    model:backward(input, df_do)
   

    if opt.L1reg ~= 0 then
      local norm, sign = torch.norm, torch.sign
      f = f + opt.L1reg * norm(parameters,1)
      gradParameters:add( sign(parameters):mul(opt.L1reg) )
    end
    if opt.L2reg ~= 0 then
      local norm, sign = torch.norm, torch.sign
      f = f + opt.L2reg * norm(parameters,2)^2/2
      parametersClone:copy(parameters)
      gradParameters:add( parametersClone:mul(opt.L2reg) )
    end
    --  gradParameters:clamp(-opt.gradClip, opt.gradClip)

    return f,gradParameters
  end
  

  local fx,dfdx = feval(parameters)
 
 -- print(torch.norm(gradParameters))
  dfdx:mul(-state.optconf.lr)
  --print("!!!!!!")
  --print(torch.norm(gradParameters))
 

  cost = cost + fx
  model:get(1).weight:narrow(1,1,2):fill(0)
  --print("[Lua][calCudaGradientsStorage] ", gradParameters:narrow(1,1200000,10))
  return gradParameters:storage()
end

-- @return storage of the weights, i.e., parameters:storage() 
function getCudaWeightsStorage()
  return parameters:storage()
end


