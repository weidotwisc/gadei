require 'cutorch'
require 'xlua'
require 'optim'
--require 'gadei-optim'
require 'nn'
require 'gadei'
dofile './provider.lua'
local c = require 'trepl.colorize'
require 'wei_sgd'
opt = lapp[[
   -s,--save                  (default "logs")      subdirectory to save logs
   -l,--load                  (default "none")      subdirectory to load model
   -b,--batchSize             (default 128)          batch size
   -r,--learningRate          (default 1)        learning rate
   --learningRateDecay        (default 1e-7)      learning rate decay
   --weightDecay              (default 0.0005)      weightDecay
   -m,--momentum              (default 0.9)         momentum
   --epoch_step               (default 25)          epoch step
   --model                    (default vgg_bn_drop)     model name
   --max_epoch                (default 300)           maximum number of iterations
   --backend                  (default nn)            backend
   --type                     (default cuda)          cuda/float/cl
   --gadei_conf               (default "./gadei.conf") gadei configuration
   --gadei_lid                (default 0)             learner id
   --gadei_solver             (default ASGD)          solver type(ASGD|MAVG|CMAVG)
   --gpu_id                   (default 1)             gpu id
   --gadei_ci                  (default 1)             communication interval

]]

print(opt)
cutorch.setDevice(opt.gpu_id)
torch.manualSeed(opt.gadei_lid)
cutorch.manualSeed(opt.gadei_lid)
math.randomseed(opt.gadei_lid)

do -- data augmentation module
  local BatchFlip,parent = torch.class('nn.BatchFlip', 'nn.Module')

  function BatchFlip:__init()
    parent.__init(self)
    self.train = true
  end

  function BatchFlip:updateOutput(input)
    if self.train then
      local bs = input:size(1)
      local flip_mask = torch.randperm(bs):le(bs/2)
      for i=1,input:size(1) do
        if flip_mask[i] == 1 then image.hflip(input[i], input[i]) end
      end
    end
    self.output:set(input)
    return self.output
  end
end

local function cast(t)
   if opt.type == 'cuda' then
      require 'cunn'
      return t:cuda()
   elseif opt.type == 'float' then
      return t:float()
   elseif opt.type == 'cl' then
      require 'clnn'
      return t:cl()
   else
      error('Unknown type '..opt.type)
   end
end

print(c.blue '==>' ..' configuring model')
local model = nn.Sequential()
model:add(nn.BatchFlip():float())
model:add(cast(nn.Copy('torch.FloatTensor', torch.type(cast(torch.Tensor())))))
model:add(cast(dofile('models/'..opt.model..'.lua')))
model:get(2).updateGradInput = function(input) return end

if opt.backend == 'cudnn' then
   require 'cudnn'
   cudnn.convert(model:get(3), cudnn)
end

print(model)

print(c.blue '==>' ..' loading data')
provider = torch.load 'provider.t7'
provider.trainData.data = provider.trainData.data:float()
provider.testData.data = provider.testData.data:float()

confusion = optim.ConfusionMatrix(10)

print('Will save at '..opt.save)
paths.mkdir(opt.save)
testLogger = optim.Logger(paths.concat(opt.save, 'test.log'))
testLogger:setNames{'% mean class accuracy (train set)', '% mean class accuracy (test set)'}
testLogger.showPlot = false

parameters,gradParameters = model:getParameters()
--print("PLATIMUM [yf_train] param[101] gradparams[101]", parameters[101], gradParameters[101])

if(opt.load ~= "none") then
   local filename = opt.load --paths.concat(opt.load, 'model.net')
   io.write("load file name, ", filename)
   io.flush()
   --model:get(3) = torch.load(filename)
   parameters:copy( torch.load(filename) )
  
end 


print(c.blue'==>' ..' setting criterion')
criterion = cast(nn.CrossEntropyCriterion())


print(c.blue'==>' ..' configuring optimizer')
optimState = {
  learningRate = opt.learningRate,
  weightDecay = opt.weightDecay,
  momentum = opt.momentum,
  learningRateDecay = opt.learningRateDecay,
  psfile = psfd,
}
print('storage size: '..parameters:storage():size())

gadei.init(opt.gadei_conf, opt.gadei_lid)

if opt.gadei_lid == 0 then
  gadei.copy_out(parameters)
end

gadei.barrier()
gadei.copy_in(parameters)
gadei.barrier()
trainTime = 0
trainTimes = 0
trainTic= nil
pullTime = 0
pullTimes = 0
pullTic = nil
pushTime = 0
pushTimes = 0
pushTic = nil

loss = 0
lossQuantity=0

--print("PLATIMUM [yf_train] after barrier param[101] gradparams[101]", parameters[101], gradParameters[101])
local_epoch = gadei.get_which_epoch()
epoch = local_epoch

function train()
  model:training()
  --epoch = epoch or 1
 
  -- drop learning rate every "epoch_step" epochs
 -- if epoch % opt.epoch_step == 0 then optimState.learningRate = optimState.learningRate/2 end
  
  print(c.blue '==>'.." online epoch # " .. epoch .. ' [batchSize = ' .. opt.batchSize .. ']')

  local targets = cast(torch.FloatTensor(opt.batchSize))
  local indices = torch.randperm(provider.trainData.data:size(1)):long():split(opt.batchSize)
  -- remove last element so that all the batches have equal size
  indices[#indices] = nil

  local tic = torch.tic()
  for t,v in ipairs(indices) do
    --xlua.progress(t, #indices)
    
    local inputs = provider.trainData.data:index(1,v)
    targets:copy(provider.trainData.labels:index(1,v))

    local feval = function(x)
      if x ~= parameters then parameters:copy(x) end
      gradParameters:zero()
      
      local outputs = model:forward(inputs)
      local f = criterion:forward(outputs, targets)
      loss = loss + f
      lossQuantity = lossQuantity + 1
      local df_do = criterion:backward(outputs, targets)
      model:backward(inputs, df_do)

      confusion:batchAdd(outputs, targets)
      --print(" ---- ")
      --print("yf_train feval dfdx[101], ", gradParameters[101])
      
      return f,gradParameters
    end
    

    if(opt.gadei_solver == 'ASGD') then
       trainTic = torch.tic()
       mysgd(feval, parameters, optimState) -- we don't support CI > 1 ASGD yet 2017-05-26
       trainTime = trainTime + torch.toc(trainTic)
       trainTimes = trainTimes + 1
       pullTic = torch.tic()
       local gotNewWeights = gadei.pull(parameters)
       while(gotNewWeights == 0) do
	  gotNewWeights = gadei.pull(parameters)
       end
    --print("yf_train after gadei pull param[101], ", parameters[101])
       pullTime = pullTime + torch.toc(pullTic)
       pullTimes = pullTimes + 1
    elseif(opt.gadei_solver == 'MAVG' or opt.gadei_solver == "CMAVG") then
       trainTic = torch.tic()
       optim.sgd(feval, parameters, optimState)
       trainTime = trainTime + torch.toc(trainTic)
       trainTimes = trainTimes + 1
       if(trainTimes % opt.gadei_ci == 0) then -- support CI for cifar, 2017-05-26
	  pushTic = torch.tic()
	  
	  gadei.push(parameters)
	  pushTime = pushTime + torch.toc(pushTic)
	  pushTimes = pushTimes + 1
	  pullTic = torch.tic()
	  gadei.pull(parameters)
	  pullTime = pullTime + torch.toc(pullTic)
	  pullTimes = pullTimes + 1
       end
       
    end

    epoch = gadei.get_which_epoch()
    if( (local_epoch ~= epoch) ) then
       if epoch % opt.epoch_step == 0 then optimState.learningRate = optimState.learningRate/2 end
       local_epoch = epoch
       -- train accuracy
       confusion:updateValids()
       print(('Train accuracy: '..c.cyan'%.2f'..' %%\t time: %.2f s'):format(
		confusion.totalValid * 100, torch.toc(tic)))
       train_acc = confusion.totalValid * 100
       confusion:zero()
       if(opt.gadei_lid == 0) then
	  model:evaluate()
	  test()
	  model:training()
	  print("\n avg loss for 1 epoch = " .. tostring(loss/lossQuantity) )
          loss=0
          lossQuantity=0
       end
    end
    if(epoch > opt.max_epoch) then
       return
    end
  
    
    --print("SILVER [yf_train] pulled parameters[101] ", parameters[101])
  end

  
  --epoch = epoch + 1
end


function test()
  -- disable flips, dropouts and batch normalization
  model:evaluate()
  print(c.blue '==>'.." testing")
  local bs = 125
  for i=1,provider.testData.data:size(1),bs do
    local outputs = model:forward(provider.testData.data:narrow(1,i,bs))
    confusion:batchAdd(outputs, provider.testData.labels:narrow(1,i,bs))
  end

  confusion:updateValids()
  print('Test accuracy:', confusion.totalValid * 100)
  
  --if testLogger then -- commented out by Wei 2017-05-30, so we dont save stuff
  if false then 
    paths.mkdir(opt.save)
    testLogger:add{train_acc, confusion.totalValid * 100}
    testLogger:style{'-','-'}
    testLogger:plot()

    local base64im
    do
      os.execute(('convert -density 200 %s/test.log.eps %s/test.png'):format(opt.save,opt.save))
      os.execute(('openssl base64 -in %s/test.png -out %s/test.base64'):format(opt.save,opt.save))
      local f = io.open(opt.save..'/test.base64')
      if f then base64im = f:read'*all' end
    end

    local file = io.open(opt.save..'/report.html','w')
    file:write(([[
    <!DOCTYPE html>
    <html>
    <body>
    <title>%s - %s</title>
    <img src="data:image/png;base64,%s">
    <h4>optimState:</h4>
    <table>
    ]]):format(opt.save,epoch,base64im))
    for k,v in pairs(optimState) do
      if torch.type(v) == 'number' then
        file:write('<tr><td>'..k..'</td><td>'..v..'</td></tr>\n')
      end
    end
    file:write'</table><pre>\n'
    file:write(tostring(confusion)..'\n')
    file:write(tostring(model)..'\n')
    file:write'</pre></body></html>'
    file:close()
  end

  -- save model every 50 epochs
  --if epoch % 50 == 0 then
  if epoch % 5000 == 0 then -- changed by Wei 2017-05-30, so that it doesnt  save anything
    local filename = paths.concat(opt.save, 'model.net')
    print('==> saving model to '..filename)
    --torch.save(filename, model:get(3):clearState())
    torch.save(filename, parameters)
  end

  confusion:zero()
end

totalTimeTic = torch.tic()
while(epoch <= opt.max_epoch) do
  train()
   --test()
end
totalTime = torch.toc(totalTimeTic)


print('totatl time(s):', torch.toc(totalTimeTic))
print(('trainTimes\ttrainTime\tpullTimes\tpullTime\tpushTimes\tpushTime'))
print(('%d\t%f\t%d\t%f\t%d\t%f'):format(trainTimes,trainTime,pullTimes,pullTime,pushTimes,pushTime))
print("about to reclaim gadei learner ", opt.gadei_lid)
gadei.reclaim()
