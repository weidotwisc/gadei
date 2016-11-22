-- Interface for shared memory NLC training parallelization  
require "torch"
require "nn"
require "options"

local stringx = require 'pl.stringx'
if io.open("configure", "r") then
   for line in io.lines("configure") do
      local option = stringx.split(line, '=')
      if type(opt[option[1]]) == 'number' then
         opt[option[1]] = tonumber(option[2])
      elseif type(opt[option[1]]) == 'boolean' then
         if option[2] == "true" then
            opt[option[1]] = true
         elseif option[2] == "false" then
            opt[option[1]] = false
         end
      elseif type(opt[option[1]]) == 'string' then
         opt[option[1]] = option[2]
      else
	 print("[LUA] tester_ipc " .. option[1] .. " is ignored" )
      end
   end
end

------------------------ Initialization related ---------------------

function init()
  print(" test init ")
   if(getPlatform() == 1) then
    opt.type = 'cuda'
    require("cutorch")
    require("cunn")
    torch.setdefaulttensortype('torch.CudaTensor')
    cutorch.setDevice(1) -- add support for running on GPU
  else
    opt.type = 'float'
    torch.setdefaulttensortype('torch.FloatTensor')
  end
  torch.setdefaulttensortype('torch.FloatTensor')
  torch.setnumthreads(1)
  torch.manualSeed(1)
  math.randomseed(1)
  
  io.flush()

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

  model = nn.Sequential()
  model:add(nn.LookupTable(mapWordIdx2Vector:size()[1], opt.embeddingDim))
  model:add(nn.View(opt.batchSize*trainDataTensor:size()[2], opt.embeddingDim))
  model:add(nn.Linear(opt.embeddingDim, opt.wordHiddenDim))
  model:add(nn.View(opt.batchSize, trainDataTensor:size()[2], opt.wordHiddenDim))
  model:add(nn.Tanh())
  model:add(nn.TemporalConvolution(opt.wordHiddenDim, opt.numFilters, opt.contConvWidth))
  model:add(nn.Max(2))
  model:add(nn.Tanh())
  model:add(nn.Linear(opt.numFilters, opt.hiddenDim))
  model:add(nn.Tanh())
  model:add(nn.Linear(opt.hiddenDim, opt.numLabels))
  model:add(nn.LogSoftMax())
  model:get(1).weight:copy(mapWordIdx2Vector)

  

  --parameters:fill(0)
  --gradParameters:fill(0)

  fbok=nil
  model_test = nn.Sequential()
  if fbok then
    model_test:add(nn.LookupTableGPU(mapWordIdx2Vector:size()[1], opt.embeddingDim))
  else
    model_test:add(nn.LookupTable(mapWordIdx2Vector:size()[1], opt.embeddingDim))
  end
  model_test:add(nn.View(opt.batchSizeTest*validDataTensor:size()[2], opt.embeddingDim))
  model_test:add(nn.Linear(opt.embeddingDim, opt.wordHiddenDim))
  model_test:add(nn.View(opt.batchSizeTest, validDataTensor:size()[2], opt.wordHiddenDim))
  model_test:add(nn.Tanh())
  if fbok then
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

  if(getPlatform() == 1) then
      model:cuda()
      model_test:cuda()
  end
  model_test:get(1).weight = model:get(1).weight
  model_test:get(3).weight = model:get(3).weight
  model_test:get(3).bias = model:get(3).bias
  model_test:get(6).weight = model:get(6).weight
  model_test:get(6).bias = model:get(6).bias
  model_test:get(9).weight = model:get(9).weight
  model_test:get(9).bias = model:get(9).bias
  model_test:get(11).weight = model:get(11).weight
  model_test:get(11).bias = model:get(11).bias
  
  validState = {}
  testState = {}
  epoch = 0

  if(getPlatform() == 1) then
     print("[Lua], tester using GPU")
     trainDataTensor =  trainDataTensor:cuda()
     trainDataTensor_y =  trainDataTensor_y:cuda()
     validDataTensor = validDataTensor:cuda()
     testDataTensor = testDataTensor:cuda()
  end

  parameters,gradParameters = model:getParameters()
end

--
--@return return how many epochs to run, in the view of parameter server
--
function getNumEpochs()
  return opt.epoch
end

-- @return minibatch size
function getMBSize()
   print("[Lua] getMBSize, ", opt.batchSize)
   return opt.batchSize
end

function getTrainingSampleNum()
  return 2460
end

-- @return total number of server update times needed
function getTotalUpdateTimes()
    return getNumEpochs()*getTrainingSampleNum()/getMBSize()
end

-- @return model size in Bytes
function getModelSize()
  return parameters:size()[1] * 4
end

-- @return model number of parameters
function getModelElemNum()
  return parameters:size()[1]
end

-- @return platform info, 0: CPU, 1: GPU
function getPlatform()
  return 1
end

------------------------- Training Related -------------------------------------------


-- @return param's storage i.e. parameters:storage()
function getWeightsStorage()
  return parameters:storage()
end

-- @return gradient's storage i.e. gradients:storage()
function getGradStorage()
	return gradParameters:storage()
end

-- apply gradients to the weights, assuming the gradients are already copied here
function applyGrad()
  --print('[Lua] gradParam', gradParameters:narrow(1,1200000,10))
  --print("@@@@@@@")
  --print(torch.norm(gradParameters))
  parameters:add(gradParameters)
  model:get(1).weight:narrow(1,1,2):fill(0)
end

--print (getTotalUpdateTimes())


------------------------   Testing --------------------------------------------------
--[[ current torch level style of calling test
epoch = 1
validState = {}
testState = {}
while epoch <= opt.epoch do
   train()
   test(validDataTensor, validDataTensor_y, validState)
   test(testDataTensor, testDataTensor_y, testState)
   epoch = epoch + 1
end
--]]

function testValid()
   epoch = epoch + 1
    local inputDataTensor = validDataTensor
    local inputTarget = validDataTensor_y
    
    local state = validState
    --local time = sys.clock()
    model_test:evaluate()
    local bs = opt.batchSizeTest
    local batches = inputDataTensor:size()[1]/bs
    local correct = 0
    local curr = -1
    for t = 1,batches,1 do
        curr = t
        local begin = (t - 1)*bs + 1
        local input = inputDataTensor:narrow(1, begin , bs)

        local pred = model_test:forward(input)
        local prob, pos = torch.max(pred, 2)
      
        for m = 1,bs do
           for k,v in ipairs(inputTarget[begin+m-1]) do
            if pos[m][1] == v then
                correct = correct + 1
                break
            end
          end 
        end     
    end

    local rest_size = inputDataTensor:size()[1] - curr * bs
    if rest_size > 0 then
       local input
       if opt.type == 'cuda' then
          input = torch.CudaTensor(bs, inputDataTensor:size(2)):zero()
       else
          input = torch.FloatTensor(bs, inputDataTensor:size(2)):zero()
       end
       input:narrow(1,1,rest_size):copy(inputDataTensor:narrow(1, curr*bs + 1, rest_size))
       local pred = model_test:forward(input)
       local prob, pos = torch.max(pred, 2)
       for m = 1,rest_size do
           for k,v in ipairs(inputTarget[curr*bs+m]) do
            if pos[m][1] == v then
                correct = correct + 1
                break
            end
          end
       end
    end

    state.bestAccuracy = state.bestAccuracy or 0
    state.bestEpoch = state.bestEpoch or 0
    local currAccuracy = correct/(inputDataTensor:size()[1])
    if currAccuracy > state.bestAccuracy then state.bestAccuracy = currAccuracy; state.bestEpoch = epoch end
    print(string.format("Valid Epoch %s Accuracy: %s, best Accuracy: %s on epoch %s", epoch, currAccuracy, state.bestAccuracy, state.bestEpoch ))
end

function testTest()
    --print("[Lua][testTest] model_test", model_test:get(6).weight:narrow(1,1,1))
    --print("[Lua][testTest] model", model:get(6).weight:narrow(1,1,1))
    local inputDataTensor = testDataTensor
    local inputTarget = testDataTensor_y
    local state = testState
    --local time = sys.clock()
    model_test:evaluate()
    local bs = opt.batchSizeTest
    local batches = inputDataTensor:size()[1]/bs
    local correct = 0
    local curr = -1
    for t = 1,batches,1 do
        curr = t
        local begin = (t - 1)*bs + 1
        local input = inputDataTensor:narrow(1, begin , bs)

        local pred = model_test:forward(input)
        local prob, pos = torch.max(pred, 2)
        for m = 1,bs do
           for k,v in ipairs(inputTarget[begin+m-1]) do
            if pos[m][1] == v then
                correct = correct + 1
                break
            end
          end 
        end     
    end

    local rest_size = inputDataTensor:size()[1] - curr * bs
    if rest_size > 0 then
       local input
       if opt.type == 'cuda' then
          input = torch.CudaTensor(bs, inputDataTensor:size(2)):zero()
       else
          input = torch.FloatTensor(bs, inputDataTensor:size(2)):zero()
       end
       input:narrow(1,1,rest_size):copy(inputDataTensor:narrow(1, curr*bs + 1, rest_size))
       local pred = model_test:forward(input)
       local prob, pos = torch.max(pred, 2)
       for m = 1,rest_size do
           for k,v in ipairs(inputTarget[curr*bs+m]) do
            if pos[m][1] == v then
                correct = correct + 1
                break
            end
          end
       end
    end

    state.bestAccuracy = state.bestAccuracy or 0
    state.bestEpoch = state.bestEpoch or 0
    local currAccuracy = correct/(inputDataTensor:size()[1])
    if currAccuracy > state.bestAccuracy then state.bestAccuracy = currAccuracy; state.bestEpoch = epoch end
    print(string.format("Test Epoch %s Accuracy: %s, best Accuracy: %s on epoch %s", epoch, currAccuracy, state.bestAccuracy, state.bestEpoch ))
end

