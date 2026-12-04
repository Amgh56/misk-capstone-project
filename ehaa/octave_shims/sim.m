% Stand-in for MATLAB Neural Network Toolbox sim(), for COVAREP's creak detector only.
% Its saved net (system_net_creak.mat, MATLAB R2011a) is feedforward: 36 inputs ->
% 32 tansig -> 1 logsig. COVAREP already scales the inputs to [-1, 1] itself, so no
% extra input processing is applied here. Checked against CMU-MOSEI's creak values
% with scripts/validate_mosei.py.
function y = sim(net, X)
  if ~isstruct(net) || numel(net.IW) < 1 || numel(net.LW) < 2 || ~isequal(size(net.IW{1,1}, 2), size(X, 1))
    error('octave_shims/sim: only the 2-layer COVAREP creak network is supported');
  end
  h = tanh(net.IW{1,1} * X + net.b{1});            % tansig
  y = 1 ./ (1 + exp(-(net.LW{2,1} * h + net.b{2}))); % logsig
end
