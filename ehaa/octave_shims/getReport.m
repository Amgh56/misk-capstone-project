% Octave lacks MException.getReport, which COVAREP_feature_extraction.m calls on errors.
function s = getReport(err)
  s = err.message;
  for k = 1:numel(err.stack)
    s = sprintf('%s\n  at %s line %d', s, err.stack(k).name, err.stack(k).line);
  end
end
