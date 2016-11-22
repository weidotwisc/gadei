
require 'torch'

optim = {}

-- optimizations
require('gadei-optim.gadei_sgd')
require('gadei-optim.cg')
require('gadei-optim.asgd')
require('gadei-optim.nag')
require('gadei-optim.fista')
require('gadei-optim.lbfgs')
require('gadei-optim.adagrad')
require('gadei-optim.rprop')
require('gadei-optim.adam')
require('gadei-optim.adamax')
require('gadei-optim.rmsprop')
require('gadei-optim.adadelta')
require('gadei-optim.cmaes')

-- line search functions
require('gadei-optim.lswolfe')

-- helpers
require('gadei-optim.polyinterp')
require('gadei-optim.checkgrad')

-- tools
require('gadei-optim.ConfusionMatrix')
require('gadei-optim.Logger')

return optim
