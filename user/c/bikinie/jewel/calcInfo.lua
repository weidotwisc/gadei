#!/opt/share/torch-7.0/bin/th
--require 'rnn'
--dofile('AddConstantNeg.lua')
dofile('options.lua')

local stringx = require 'pl.stringx'
local optmap = {}
local skip = {}

skip["modelSize"]=true
skip['modelElemNum']=true
skip['onGPU']=true
skip['testOnGPU']=true
skip['psOmpThdNum']=true
skip['optLevel']=true
skip['psAddLevel']=true
skip['numEpochs']=true
skip['totalUpdateTimes']=true
--skip['lockfree']=true
--skip['batchSize']=true
--skip['testFreq']=true
for line in io.lines("configure") do
   local option = stringx.split(line, '=')
   if skip[option[1]] then
      print("Delete previous defined values in configure" .. option[1] .. " because it won't write back")
   else
      optmap[option[1]] = option[2]
   end
end
fp = io.open("configure", "w+" )
for k,v in pairs(optmap) do
   fp:write(string.format("%s=%s\n", k,v ))
end
fp:close()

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
      end
   end
end

print(opt)
--opt.rundir = cmd:string('experiment', opt, {dir=true})
--paths.mkdir(opt.rundir)
--cmd:log(opt.rundir .. '/log', params)

if opt.type == 'cuda' then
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
else
   fbok = false
   cudnnok = false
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



if opt.type == 'float' then
   print('==> switching to floats')
   require 'torch'
   require 'nn'
   require 'optim'
   torch.setdefaulttensortype('torch.FloatTensor')
elseif opt.type == 'cuda' then
   print('==> switching to CUDA')
   require 'cutorch'
   require 'cunn'
   require 'optim'
   torch.setdefaulttensortype('torch.FloatTensor')
   cutorch.setDevice(opt.gpuID)
   print('GPU DEVICE ID = ' .. cutorch.getDevice())
end
print("####")
print("default tensor type"  .. torch.getdefaulttensortype())
collectgarbage()
collectgarbage()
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

  parameters,gradParameters = model:getParameters()


  modelSize = 4*parameters:size()[1]
  modelElemNum = parameters:size()[1]
  onGPU=1
  testOnGPU=1
  testFreq=opt.testFreq
  psOmpThdNum=4
  optLevel=2
  lockfree=opt.lockfree
  psAddLevel=0
  numEpochs=opt.epoch
  batchSize=opt.batchSize
  totalUpdateTimes = (trainDataTensor:size()[1]/opt.batchSize) * opt.epoch
  fp = io.open("configure", "a+" )
  fp:write(string.format("modelSize=%s\n", modelSize))
  fp:write(string.format("modelElemNum=%s\n", modelElemNum))
  fp:write(string.format("onGPU=%s\n", onGPU))
  fp:write(string.format("testOnGPU=%s\n", testOnGPU))
  fp:write(string.format("testFreq=%s\n", testFreq))
  fp:write(string.format("psOmpThdNum=%s\n", psOmpThdNum))
  fp:write(string.format("optLevel=%s\n", optLevel))
  fp:write(string.format("lockfree=%s\n", lockfree))
  fp:write(string.format("psAddLevel=%s\n", psAddLevel))
  fp:write(string.format("numEpochs=%s\n", numEpochs))
  fp:write(string.format("batchSize=%s\n", batchSize))
  fp:write(string.format("totalUpdateTimes=%s\n", totalUpdateTimes))
  fp:close()

