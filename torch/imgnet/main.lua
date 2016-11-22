--
--  Copyright (c) 2014, Facebook, Inc.
--  All rights reserved.
--
--  This source code is licensed under the BSD-style license found in the
--  LICENSE file in the root directory of this source tree. An additional grant
--  of patent rights can be found in the PATENTS file in the same directory.
--
require 'torch'
require 'cutorch'
require 'paths'
require 'xlua'
require 'optim'
require 'nn'
require 'gadei'

torch.setdefaulttensortype('torch.FloatTensor')

local opts = paths.dofile('opts.lua')

opt = opts.parse(arg)

nClasses = opt.nClasses

-- added by Wei , 2016-07-30 ---
print(opt)
cutorch.setDevice(opt.GPU)
torch.manualSeed(opt.gadei_lid)
cutorch.manualSeed(opt.gadei_lid)
math.randomseed(opt.gadei_lid)
-- end of added by Wei, 2016-7-30 ---

paths.dofile('util.lua')
paths.dofile('model.lua')
opt.imageSize = model.imageSize or opt.imageSize
opt.imageCrop = model.imageCrop or opt.imageCrop

print(opt)

cutorch.setDevice(opt.GPU) -- by default, use GPU 1
torch.manualSeed(opt.manualSeed)

print('Saving everything to: ' .. opt.save)
os.execute('mkdir -p ' .. opt.save)

paths.dofile('data.lua')
paths.dofile('train.lua')
paths.dofile('test.lua')

epoch = opt.epochNumber


-- added by Wei 2016-07-30
totalTimeTic = torch.tic()
while(epoch <= opt.nEpochs) do
  train()
   --test()
end
totalTime = torch.toc(totalTimeTic)


print('totatl time(s):', torch.toc(totalTimeTic))
print(('trainTimes\ttrainTime\tpullTimes\tpullTime\tpushTimes\tpushTime'))
print(('%d\t%f\t%d\t%f\t%d\t%f'):format(trainTimes,trainTime,pullTimes,pullTime,pushTimes,pushTime))
print("about to reclaim gadei learner ", opt.gadei_lid)
gadei.reclaim()
--- end of added by Wei 2016-07-30

-- for i=1,opt.nEpochs do
--    train()
--    test()
--    --epoch = epoch + 1
-- end
