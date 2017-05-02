#!/opt/share/torch-7.0/bin/th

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

cmd = torch.CmdLine('_')
cmd:text()
cmd:text('Options:')
cmd:option('-seed', 1, 'fixed input seed for repeatable experiments')
cmd:option('-threads', 1, 'number of threads')
cmd:option('-optimization', 'SGD', 'optimization method: SGD | ASGD | CG | LBFGS')
cmd:option('-learningRate', 1e-2, 'learning rate at t=0')
cmd:option('-batchSize', 1, 'mini-batch size (1 = pure stochastic)')
cmd:option('-batchSizeTest', 1, 'mini-batch size (1 = pure stochastic)')
cmd:option('-learningRateDecay', 0, 'weight decay (SGD only)')
cmd:option('-momentum', 0, 'momentum (SGD only)')
cmd:option('-t0', 1, 'start averaging at t0 (ASGD only), in nb of epochs')
cmd:option('-maxIter', 2, 'maximum nb of iterations for CG and LBFGS')
cmd:option('-type', 'float', 'type: double | float | cuda')
cmd:option('-trainFile', 'train', 'input training file')
cmd:option('-validFile', 'valid', 'input validation file')
cmd:option('-testFile', 'test', 'input test file')
cmd:option('-embeddingFile', 'embedding', 'input embedding file')
cmd:option('-embeddingDim', 100, 'input word embedding dimension')
cmd:option('-contConvWidth', 2, 'continuous convolution filter width')
cmd:option('-wordHiddenDim', 200, 'first hidden layer output dimension')
cmd:option('-numFilters', 1000, 'CNN filters amount')
cmd:option('-hiddenDim', 1000, 'second hidden layer output dimension')
cmd:option('-numLabels', 311, 'label quantity')
cmd:option('-epoch', 20, 'maximum epoch')
cmd:option('-L1reg', 0, 'L1 regularization coefficient')
cmd:option('-L2reg', 1e-4, 'L2 regularization coefficient')
cmd:option('-trainMaxLength', 150, 'maximum length for training')
cmd:option('-testMaxLength', 150, 'maximum length for valid/test')
cmd:option('-trainMinLength', 40, 'maximum length for training')
cmd:option('-testMinLength', 40, 'maximum length for valid/test')
cmd:option('-gradClip', 0.5, 'gradient clamp')
cmd:option('-gpuID', 1, 'GPU ID')
cmd:option('-outputprefix', 'none', 'output file prefix')
cmd:option('-prevtime', 0, 'time start point')
cmd:option('-usefbcunn', false, 'use fbcunn')
cmd:option('-usecudnn', true, 'use cudnn')
cmd:option('-nesterov', false, 'use nesterov')
cmd:option('-saveMode', 'last', 'last|every')
-- start of gadei section 
cmd:option('-gadeiConf', './gadei_nlc.conf', 'gadei configuration file')
cmd:option('-gadeiLid', 0, 'worker id')
cmd:option('-gadeiCI', 1, 'communication interval')
cmd:option('-gadeiSolver', 'ASGD', 'solver for gadei: ASGD | MAVG | CMAVG | P2P') -- added p2p on 04-29-2017
cmd:option('-mul', 1.0, 'learning rate multiplier')
-- end of gadei section
cmd:text()
opt = cmd:parse(arg or {})
print(opt)
--opt.rundir = cmd:string('experiment', opt, {dir=true})
--paths.mkdir(opt.rundir)
--cmd:log(opt.rundir .. '/log', params)

opt.learningRate = opt.learningRate * opt.mul -- added on 2017-02-13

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
torch.setnumthreads(opt.threads)
opt.seed=opt.gadeiLid
print("Learner " .. opt.gadeiLid .. " uses seed ".. opt.seed)
torch.manualSeed(opt.seed)
math.randomseed(opt.seed)
mapWordIdx2Vector = torch.Tensor()
mapWordStr2WordIdx = {}
mapWordIdx2WordStr = {}
trainDataSet = {}
validDataSet = {}
testDataSet = {}
trainDataTensor = torch.Tensor()
trainDataTensor_y = torch.Tensor()
validDataTensor = torch.Tensor()
validDataTensor_y = {}
testDataTensor = torch.Tensor()
testDataTensor_y = {}


dofile 'prepareData.lua'
if opt.type == 'cuda' then
  trainDataTensor =  trainDataTensor:cuda()
  trainDataTensor_y =  trainDataTensor_y:cuda()
  validDataTensor = validDataTensor:cuda()
  testDataTensor = testDataTensor:cuda()
end
dofile 'train.lua'
collectgarbage()
collectgarbage()

require 'gadei'

gadei.init(opt.gadeiConf, opt.gadeiLid)
if opt.gadeiLid == 0 then
   print('parametesr type and size', torch.type(parameters), parameters:storage():size())
  gadei.copy_out(parameters)
end
print('about to go into 1st barrier')
gadei.barrier()
print('about to leave 1st barrier')
gadei.copy_in(parameters)
print('about to go into 2nd barrier')
gadei.barrier()
print('about to leave 2nd barrier')


epoch = 1
validState = {}
testState = {}
trainTime = 0
trainTimes = 0
trainTic= nil
pullTime = 0
pullTimes = 0
pullTic = nil
pushTime = 0
pushTimes = 0
pushTic = nil

totalTimeTic = torch.tic()
while epoch <= opt.epoch do
   train() -- train one epoch
   
   --test(validDataTensor, validDataTensor_y, validState) -- just test the valid dataset
   --test(testDataTensor, testDataTensor_y, testState)
   if opt.outputprefix ~= 'none' then
      if opt.saveMode == 'last' and epoch == opt.epoch then
         local t = sys.toc()
         saveModel(t + opt.prevtime)
         local obj = {
            em = model:get(1).weight,
            s2i = mapWordStr2WordIdx,
            i2s = mapWordIdx2WordStr
         }
         torch.save(opt.outputprefix .. string.format("_%010.2f_embedding", t + opt.prevtime), obj)
      elseif opt.saveMode == 'every'  then
         local t = sys.toc()
         saveModel(t + opt.prevtime)
         local obj = {
            em = model:get(1).weight,
            s2i = mapWordStr2WordIdx,
            i2s = mapWordIdx2WordStr
         }
         torch.save(opt.outputprefix .. string.format("_%010.2f_embedding", t + opt.prevtime), obj)
      end
   end
   --epoch = epoch + 1
end
totalTime = torch.toc(totalTimeTic)
print("learner ", opt.gpuID, "has finished")
print('totatl time(s):', torch.toc(totalTimeTic))
print(('trainTimes\ttrainTime\tpullTimes\tpullTime\tpushTimes\tpushTime'))
print(('%d\t%f\t%d\t%f\t%d\t%f'):format(trainTimes,trainTime,pullTimes,pullTime,pushTimes,pushTime))
gadei.reclaim() -- added on 2016-07-16 reclaim resources
