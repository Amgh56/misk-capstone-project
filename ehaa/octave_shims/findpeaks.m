% MATLAB-default findpeaks(x) for COVAREP under Octave.
% Octave's signal-package findpeaks defaults (MinPeakHeight=eps, MinPeakWidth=2) drop
% peaks MATLAB keeps, which breaks gci_sedreams. MATLAB semantics: every strict local
% maximum, endpoints excluded, flat peaks reported at their leftmost sample.
function [pks, locs] = findpeaks(x, varargin)
  if ~isempty(varargin)
    error('octave_shims/findpeaks: only the default findpeaks(x) call is supported');
  end
  was_row = isrow(x);
  x = x(:);
  s = sign(diff(x));
  nz = find(s ~= 0);
  sz = s(nz);
  k = find(sz(1:end-1) == 1 & sz(2:end) == -1);
  locs = nz(k) + 1;
  pks = x(locs);
  if was_row
    pks = pks.'; locs = locs.';
  end
end
