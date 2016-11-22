require 'torch'
require 'cutorch'
gadei = require 'lgadei'

gadei.init('./gadei_conf', 0)

t = torch.FloatTensor(1000):cuda()

gadei.push(t)

gadei.pull(t)

os.exit()
