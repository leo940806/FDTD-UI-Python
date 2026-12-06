clc;
close all;

sz = fix((h/2)/dz);

mat = Ez;
py = size(mat)(1);
px = size(mat)(2);
pz = size(mat)(3);

measure = abs(reshape(mat(PML, :, fix(pz/2), 1), [], 1));



for t = 1:5:nt
  %% FFT
  subplot(2,1,2)
  front = mat(PML+fix(0.14*nx_inner),PML+fix(0.71*ny_inner),fix(nz/2+6),1:t);
  f_fft = abs(fft(front))/nt;
  back = mat(PML+fix(0.86*nx_inner),PML+fix(0.71*ny_inner),fix(nz/2+6),1:t);
  b_fft = abs(fft(back))/nt;
  fs = 1/dt; nf = length(b_fft);
  fx = (fs/nf)*(-nf/2 +1: 1: nf/2);

  half_t = fix(nf/2)+1;
  f_fft_log = log(f_fft);
  b_fft_log = log(b_fft);
  s21 = b_fft_log - f_fft_log;
  plot(fx(half_t:t), fftshift(s21)(half_t:t)); ylim([-10,1]);
##  plot(fx(half_t:t), (fftshift(f_fft)(half_t:t)));hold on;
##  plot(fx(half_t:t), (fftshift(b_fft)(half_t:t))); %ylim([0 5e-4]);
##  plot(mat(fix(1:nx),fix(0.66*ny),fix(nz/2+6),t))
##  ylim([-1e-1 1e-1]);
  legend("front", "back")
  hold off;


##  subplot(4,2,1)
  subplot(2,1,1)
##  pcolor(trace_geo);hold on;
##  yz = reshape(mat(:,fix(0.5*ny),:,t),       py, pz);        pcolor(1:py, 1:pz, double(yz')); xlabel('y'); ylabel('z');
##  xz = reshape(mat(fix(0.5*nx),:,:,t),      px, pz);        pcolor(1:px, 1:pz, double(xz')); xlabel('x'); ylabel('z');
  xy = reshape(mat(1:px,1:py,fix(nz/2+6),t), px, py);   pcolor(1:px, 1:py, double(xy));  xlabel('x'); ylabel('y');


  hold off;
  caxis([-1e-1 1e-1])
##  caxis([-1e-3 1e-3])

##  surf(1:px, 1:py, double(mat(:, :, sz, t)));
##  zlim([-1e-3 1e-3])


##  caxis([q/10e-10 -q/10e-10]);
  shading interp;
  axis image;
##  colormap('jet');
  colorbar;
##  plot(Ez(:,50,10, t))
##  ylim([q/10000,-q/10000])
##  surf(Ez(:,:,sz, t))
##  zlim([q/10000,-q/10000])

  title(["time:", num2str(t*dt*1e9), "ns", "\t iteration: ", num2str(t), "/", num2str(nt)]);

  drawnow;

##  subplot(4,2,2)
##  plot(mat(60,50,25,1:t));ylim([-2e-4 2e-4]);title("Top");
####  plot(mat(40,fix(py/2),fix(pz/2), 1:t));
##  xlim([0,nt])
##
##  subplot(4,2,4)
##  plot(mat(40,50,25,1:t));ylim([-2e-4 2e-4]);title("Down");
####  plot(mat(40,fix(py/2),fix(pz/2), 1:t));
##  xlim([0,nt])
##
##  subplot(4,2,6)
##  plot(mat(50,40,25,1:t));ylim([-2e-4 2e-4]);title("Left");
####  plot(mat(40,fix(py/2),fix(pz/2), 1:t));
##  xlim([0,nt])
##
##  subplot(4,2,8)
##  plot(mat(50,60,25,1:t));ylim([-2e-4 2e-4]);title("Right");
####  plot(mat(40,fix(py/2),fix(pz/2), 1:t));
##  xlim([0,nt])
##  drawnow;
####  ylim([-8e-5 8e-5])

##  subplot(2,1,2)
####  plot(mat(45,fix(py/2),fix(pz/2), 1:t));xlim([0,nt]);
####  measure = measure + abs(reshape(mat(nx-PML, :, fix(pz/2), t), [], 1));
####  plot(measure);
##  plot(mat(80,50,60,1:t)); hold on; xlim([1 nt]);
##  plot(mat(20,50,60,1:t));
####  plot(mat(50,60,50,1:t));
####  plot(mat(50,40,50,1:t));
####  plot(mat(50,50,40,1:t));
####  plot(mat(50,50,60,1:t));

##  legend("front", "left")

  hold off;

end





