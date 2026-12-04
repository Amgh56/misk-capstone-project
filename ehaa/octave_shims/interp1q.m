% MATLAB's interp1q (quick linear interpolation, NaN outside the range) for Octave.
function yi = interp1q(x, y, xi)
  yi = interp1(x, y, xi, 'linear');
end
