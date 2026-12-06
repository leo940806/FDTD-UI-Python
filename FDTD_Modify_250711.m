clear all;
close all;
clc;

pause(5.0);
tic;
%% Constant init
mass_e = 9.109e-31;
planck_h = 6.626e-34;
epsilon0 = 8.85418782e-12; mu0 = 1.25663706e-6;
c = 1.0/sqrt(mu0*epsilon0);
% Vaccum
epsilon_V = 1;
mu_V = 1;
sigma_V = 0;

%% Geometry/time init
l = 1; dx = 1e-2; nx = l/dx;
x = dx:dx:l; nx = fix(l/dx);

w = 1; dy = 1e-2; ny = w/dy;
y = dy:dy:w; ny = fix(w/dy);

h = .5; dz = 1e-2; nz = h/dz;
z = dz:dz:h; nz = fix(h/dz);

dt = (1.0/c/sqrt( 1.0/(dx^2) + 1.0/(dy^2) + 1.0/(dz^2)))*0.8;
t_end = 2e-8;
nt = fix(t_end/dt);

%% Added Perfectly Matched Layer
%   --------------------------------
%   | ____________PML_____________  |
%   | |                           | |
%   |P|                           |P|
%   |M|       physical grid        |M|
%   |L|                           |L|
%   | |                           | |
%   | |___________________________| |
%   | |           PML               |
%   |-------------------------------|
PML = 0.2;   % total PML thickness as a fraction of the shortest physical dimension
PML = fix(min([nx,ny,nz])*PML/2);
if PML < 1
  error("PML thickness must be at least one grid cell.");
end
nx_inner = nx; ny_inner = ny; nz_inner = nz;
nx = nx_inner + 2*PML;
ny = ny_inner + 2*PML;
nz = nz_inner + 2*PML;
sigma_x = zeros(nx, ny, nz, 'single');
sigma_y = zeros(nx, ny, nz, 'single');
sigma_z = zeros(nx, ny, nz, 'single');
m = 3;
R = 1e-16;
neta = sqrt(mu0/epsilon0);
coef = 1;%5e-3;
sigma_max_x = -(m + 1)*log(R)/(2*neta*PML*dx)*coef;
sigma_max_y = -(m + 1)*log(R)/(2*neta*PML*dy)*coef;
sigma_max_z = -(m + 1)*log(R)/(2*neta*PML*dz)*coef;

for I = 1:PML
  xx = 1:nx; yy = 1:ny; zz = 1:nz;
  sigma_x(PML - I + 1,yy,zz) = sigma_max_x * (I/PML).^m;
  sigma_x(nx - PML + I,yy,zz) = sigma_max_x * (I/PML).^m;
  xx = 1:nx; yy = 1:ny; zz = 1:nz;
  sigma_y(xx,PML - I + 1,zz) = sigma_max_y * (I/PML).^m;
  sigma_y(xx,ny - PML + I,zz) = sigma_max_y * (I/PML).^m;
  xx = 1:nx; yy = 1:ny; zz = 1:nz;
  sigma_z(xx,yy,PML - I + 1) = sigma_max_z * (I/PML).^m;
  sigma_z(xx,yy,nz - PML + I) = sigma_max_z * (I/PML).^m;
end

##pmlx = fix(nx/4);
##pmly = fix(ny/4);
##pmlz = fix(nz/4);
##
##
##for I = 1:PML
##  xx = pmlx:3*pmlx; yy = pmly:3*pmly; zz = pmlz:3*pmlz;
##  sigma_x(PML - I + 1,yy,zz) = sigma_max_x * (I/PML).^m;
##  sigma_x(nx - (PML-I)-1,yy,zz) = sigma_max_x * (I/PML).^m;
##
##  sigma_y(xx,PML - I + 1,zz) = sigma_max_y * (I/PML).^m;
##  sigma_y(xx,ny - (PML-I)-1,zz) = sigma_max_y * (I/PML).^m;
##
##  sigma_z(xx,yy,PML - I + 1) = sigma_max_z * (I/PML).^m;
##  sigma_z(xx,yy,nz - (PML-I)-1) = sigma_max_z * (I/PML).^m;
##end

%% Material init
% Vaccum
epsilon_V = 1;
mu_V = 1;
sigma_V = 0;
% FR4
freq = 3.5e9;
epsilon_fr4 = 4.2;
mu_fr4 = 1;
sigma_fr4 = 2*pi*freq*epsilon_fr4*epsilon0*0.02;
th_fr4 = 6;
% Copper
epsilon_Cu = 1;
mu_Cu = 0.999994;
sigma_Cu = 5.8001e7;
th_Cu = 1;
% Lead
epsilon_Pb = 12.5;
mu_Pb = 0.999983;
th_Pb = nz_inner;
sigma_Pb = 4.55e6;

if fix(nz/2-th_fr4/2-1) < PML+1 || fix(nz/2+th_fr4/2+2) > PML+nz_inner
  error("PCB material layers must fit inside the unpadded z grid.");
end

% init environment
epsilon_mat = zeros(nx, ny, nz, 'single');
mu_mat = zeros(nx, ny, nz, 'single');
sigma_mat = zeros(nx, ny, nz, 'single');

er = epsilon_fr4;
mu = mu_fr4;
sigma = sigma_fr4;
th = th_fr4;

trace_geo = imread("waveguide_PCB/substrate_100x100.bmp");
if size(trace_geo, 1) ~= nx_inner || size(trace_geo, 2) ~= ny_inner
  error("Substrate bitmap dimensions must match the unpadded x-y grid.");
end
epsilon_mat(:,:,:) = epsilon_V*epsilon0;
mu_mat(:,:,:) = mu_V*mu0;
##pcolor(trace_geo);
for tx = 1:nx_inner
  for ty = 1:ny_inner
    if trace_geo(tx, ty) == 0
      epsilon_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1, fix(nz/2-th/2+1):fix(nz/2+th/2)) = er*epsilon0;
      mu_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1, fix(nz/2-th/2+1):fix(nz/2+th/2)) = mu*mu0;
      sigma_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1, fix(nz/2-th/2+1):fix(nz/2+th/2)) = sigma;
    end
  end
end

er = epsilon_Cu;
mu = mu_Cu;
sigma = sigma_Cu;
th = th_fr4;
for tx = 1:nx_inner
  for ty = 1:ny_inner
    if trace_geo(tx, ty) == 0
      epsilon_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1, fix(nz/2-th/2-1):fix(nz/2-th/2)) = er*epsilon0;
      mu_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1,      fix(nz/2-th/2-1):fix(nz/2-th/2)) = mu*mu0;
      sigma_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1,    fix(nz/2-th/2-1):fix(nz/2-th/2)) = sigma;

    end
  end
end

trace_geo = imread("waveguide_PCB/LP1_100x100.bmp");
if size(trace_geo, 1) ~= nx_inner || size(trace_geo, 2) ~= ny_inner || size(trace_geo, 3) ~= 3
  error("LP1 bitmap must be RGB and match the unpadded x-y grid.");
end
for tx = 1:nx_inner
  for ty = 1:ny_inner
    if trace_geo(tx, ty) == 0
      epsilon_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1, fix(nz/2+th/2+1):fix(nz/2+th/2+2)) = er*epsilon0;
      mu_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1,      fix(nz/2+th/2+1):fix(nz/2+th/2+2)) = mu*mu0;
      sigma_mat(PML+nx_inner-tx+1, PML+ny_inner-ty+1,    fix(nz/2+th/2+1):fix(nz/2+th/2+2)) = sigma;
    end
  end
end
red_filter  = [200,50,50];
red_pos = [0,0];
num = 1;
for x = 1:nx_inner
  for y = 1:ny_inner
    if (trace_geo(x,y,1) > red_filter(1))
      if(trace_geo(x,y,2) < red_filter(2))
        if(trace_geo(x,y,3) < red_filter(3))
          red_pos(num, 1) = x;
          red_pos(num, 2) = y;
          num = num + 1;
        end
      end
    end
  end
end
if num == 1
  error("LP1 bitmap does not contain a red source pixel.");
end
red_pos(:,1) = PML + nx_inner - red_pos(:,1) + 1;
red_pos(:,2) = PML + ny_inner - red_pos(:,2) + 1;

blue_filter = [50,50,200];
blue_pos = [0,0];
num = 1;
for x = 1:nx_inner
  for y = 1:ny_inner
    if (trace_geo(x,y,1) < blue_filter(1))
      if(trace_geo(x,y,2) < blue_filter(2))
        if(trace_geo(x,y,3) > blue_filter(3))
          blue_pos(num, 1) = PML + nx_inner - x + 1;
          blue_pos(num, 2) = PML + ny_inner - y + 1;
          epsilon_mat(PML+x, PML+y, fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = er*epsilon0;
          mu_mat(     PML+x, PML+y, fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = mu*mu0;
          sigma_mat(  PML+x, PML+y, fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = sigma;



          num = num + 1;
        end
      end
    end
  end
end
##blue_pos = 100 - blue_pos + 1;

% Match magnetic PML conductivity to the local electric PML conductivity:
% sigma_m / mu = sigma_e / epsilon.
sigma_xm = sigma_x .* mu_mat ./ epsilon_mat;
sigma_ym = sigma_y .* mu_mat ./ epsilon_mat;
sigma_zm = sigma_z .* mu_mat ./ epsilon_mat;

##for n = 1:size(blue_pos)(1)
##  epsilon_mat(blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = er*epsilon0;
##  mu_mat(     blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = mu*mu0;
##  sigma_x(    blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = sigma;
##  sigma_y(    blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = sigma;
##  sigma_z(    blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = sigma;
##  sigma_xm(   blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = 0;
##  sigma_ym(   blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = 0;
##  sigma_zm(   blue_pos(n,1), blue_pos(n,2), fix(nz/2-th/2-1):fix(nz/2+th/2+2)) = 0;
##end




%% Field init
Ex  = zeros(nx, ny+1, nz+1, nt, 'single');
Exy = zeros(nx, ny+1, nz+1, nt, 'single');
Exz = zeros(nx, ny+1, nz+1, nt, 'single');
Ey  = zeros(nx+1, ny, nz+1, nt, 'single');
Eyx = zeros(nx+1, ny, nz+1, nt, 'single');
Eyz = zeros(nx+1, ny, nz+1, nt, 'single');
Ez  = zeros(nx+1, ny+1, nz, nt, 'single');
Ezx = zeros(nx+1, ny+1, nz, nt, 'single');
Ezy = zeros(nx+1, ny+1, nz, nt, 'single');
Hx  = zeros(nx, ny+1, nz+1, nt, 'single');
Hxy = zeros(nx, ny+1, nz+1, nt, 'single');
Hxz = zeros(nx, ny+1, nz+1, nt, 'single');
Hy  = zeros(nx+1, ny, nz+1, nt, 'single');
Hyx = zeros(nx+1, ny, nz+1, nt, 'single');
Hyz = zeros(nx+1, ny, nz+1, nt, 'single');
Hz  = zeros(nx+1, ny+1, nz, nt, 'single');
Hzx = zeros(nx+1, ny+1, nz, nt, 'single');
Hzy = zeros(nx+1, ny+1, nz, nt, 'single');
Eqx = zeros(nx, ny, nz, nt, 'single');
Eqy = zeros(nx, ny, nz, nt, 'single');
Eqz = zeros(nx, ny, nz, nt, 'single');


%% Source init
f = freq;
Source_xyz = [10*dx,w/2+dy,h/2];
Source_pos = PML + fix(Source_xyz./[dx,dy,dz]);
##Source_pos = fix([20 20 13]);
q = -1.6e-19;
s_v = [0.2,0,0];
s_a = [0,0,0];
Source_exist = 0;
Source_end = 0;
Eqx = zeros(nx, ny, nz);
Eqy = zeros(nx, ny, nz);
Eqz = zeros(nx, ny, nz);
rxyz = 0;
rxz = 0;
Eqxyz = 0;
theta = 0;
phi = 0;
[gx, gy, gz] = ndgrid(1:nx, 1:ny, 1:nz);

velocity = sqrt((s_v(1)*dx)^2 + (s_v(2)*dy)^2 + (s_v(3)*dz)^2) / dt;
percentage_c = velocity/c * 100;
str = ["speed: ", num2str(percentage_c), "% of c"];
disp(str);


%% Update equation
wb = waitbar(0, 'Calculations in progress...');
k1 = dt/epsilon0;
k2 = -dt/mu0;

% Assume:
% - Exy, Exz, Eyx, Eyz, Ezx, Ezy, Hxy, Hxz, Hyx, Hyz, Hzx, Hzy are allocated and initialized.
% - Ex, Ey, Ez, Hx, Hy, Hz are allocated and initialized.
% - sigma_mat, sigma_x, sigma_y, sigma_z, epsilon_mat, mu_mat are size (nx,ny,nz).
% - dt, dx, dy, dz are defined.

% Electric coefficients include material loss plus directional PML loss.
a_x_E = (1 - (sigma_mat + sigma_x)*dt./(2*epsilon_mat)) ./ (1 + (sigma_mat + sigma_x)*dt./(2*epsilon_mat));
b_x_E = (dt./epsilon_mat) ./ (1 + (sigma_mat + sigma_x)*dt./(2*epsilon_mat));
a_y_E = (1 - (sigma_mat + sigma_y)*dt./(2*epsilon_mat)) ./ (1 + (sigma_mat + sigma_y)*dt./(2*epsilon_mat));
b_y_E = (dt./epsilon_mat) ./ (1 + (sigma_mat + sigma_y)*dt./(2*epsilon_mat));
a_z_E = (1 - (sigma_mat + sigma_z)*dt./(2*epsilon_mat)) ./ (1 + (sigma_mat + sigma_z)*dt./(2*epsilon_mat));
b_z_E = (dt./epsilon_mat) ./ (1 + (sigma_mat + sigma_z)*dt./(2*epsilon_mat));

% Magnetic coefficients use the matched PML conductivity; outside the PML it is zero.

a_x_H = (1 - sigma_xm*dt./(2*mu_mat)) ./ (1 + sigma_xm*dt./(2*mu_mat));
b_x_H = (dt./mu_mat) ./ (1 + sigma_xm*dt./(2*mu_mat));
a_y_H = (1 - sigma_ym*dt./(2*mu_mat)) ./ (1 + sigma_ym*dt./(2*mu_mat));
b_y_H = (dt./mu_mat) ./ (1 + sigma_ym*dt./(2*mu_mat));
a_z_H = (1 - sigma_zm*dt./(2*mu_mat)) ./ (1 + sigma_zm*dt./(2*mu_mat));
b_z_H = (dt./mu_mat) ./ (1 + sigma_zm*dt./(2*mu_mat));


for t = 2:nt-1

    t_real = t * dt;

    % --- Ex split ---
    I = 1:nx; J = 2:ny; K = 2:nz;
    Exy(I,J,K,t) = a_y_E(I,J,K) .* Exy(I,J,K,t-1) + b_y_E(I,J,K) .* ...
        (Hz(I,J,K,t-1) - Hz(I,J-1,K,t-1)) / dy;
    Exz(I,J,K,t) = a_z_E(I,J,K) .* Exz(I,J,K,t-1) - b_z_E(I,J,K) .* ...
        (Hy(I,J,K,t-1) - Hy(I,J,K-1,t-1)) / dz;
    Ex(I,J,K,t)  = Exy(I,J,K,t) + Exz(I,J,K,t);

    % --- Ey split ---
    I = 2:nx; J = 1:ny; K = 2:nz;
    Eyx(I,J,K,t) = a_x_E(I,J,K) .* Eyx(I,J,K,t-1) - b_x_E(I,J,K) .* ...
        (Hz(I,J,K,t-1) - Hz(I-1,J,K,t-1)) / dx;
    Eyz(I,J,K,t) = a_z_E(I,J,K) .* Eyz(I,J,K,t-1) + b_z_E(I,J,K) .* ...
        (Hx(I,J,K,t-1) - Hx(I,J,K-1,t-1)) / dz;
    Ey(I,J,K,t)  = Eyx(I,J,K,t) + Eyz(I,J,K,t);

    % --- Ez split ---
    I = 2:nx; J = 2:ny; K = 1:nz;
    Ezx(I,J,K,t) = a_x_E(I,J,K) .* Ezx(I,J,K,t-1) + b_x_E(I,J,K) .* ...
        (Hy(I,J,K,t-1) - Hy(I-1,J,K,t-1)) / dx;
    Ezy(I,J,K,t) = a_y_E(I,J,K) .* Ezy(I,J,K,t-1) - b_y_E(I,J,K) .* ...
        (Hx(I,J,K,t-1) - Hx(I,J-1,K,t-1)) / dy;
    Ez(I,J,K,t)  = Ezx(I,J,K,t) + Ezy(I,J,K,t);


    %% Source with a point charge
##    if t_real > 0
##      if Source_pos < [fix(nx*0.50), ny, nz] && Source_pos > [0,0,0]
##        if Source_exist == 1 && Source_end == 0
##        I = 1:nx; J = 1:ny; K = 1:nz;
##        Ez(I, J, K, t) -= Eqz;
##        Ex(I, J, K, t) -= Eqx;
##        Ey(I, J, K, t) -= Eqy;
##        disp("A");
##        Source_exist = 0;   % turn off the source exist flag
##        end
##
##        s_v += s_a;
##          Source_pos = Source_pos + s_v;
##        disp(Source_pos);
##        else
##          Source_end = 1;
##          if Source_exist == 1
##            I = 1:nx; J = 1:ny; K = 1:nz;
####            Ez(I, J, K, t) -= Eqz;
####            Ex(I, J, K, t) -= Eqx;
####            Ey(I, J, K, t) -= Eqy;
##            disp("B");
##            Source_exist = 0;   % turn off the source exist flag
##          end
##        end
##      end
##
##      % Calculate distances
##      rxyz = sqrt((dx*(abs(gx - Source_pos(1)) + 0.5)).^2 + (dy*(abs(gy - Source_pos(2)) + 0.5)).^2 + (dz*(abs(gz - Source_pos(3)) + 0.5)).^2);
##      rxz = sqrt((dx*(abs(gx - Source_pos(1)) + 0.5)).^2 + (dz*(abs(gz - Source_pos(3)) + 0.5)).^2);
##
##      % Calculate angles
##      phi = asin(rxz ./ rxyz);
##      theta = acos(abs(gx - Source_pos(1))*dx ./ rxz);
##
##      % Calculate electric field magnitude
##      Eqxyz = q./ (4 * pi .* epsilon_mat .* rxyz.^2);
##
##      % Calculate electric field components
##      Eqy = Eqxyz .* cos(phi);
##      Eqx = Eqxyz .* sin(phi) .* cos(theta);
##      Eqz = Eqxyz .* sin(phi) .* sin(theta);
##
##      if Source_end == 1
####        Source_exist = 0;
##      else
##        I = 1:nx; J = 1:ny; K = 1:nz;
##        Ez(I, J, K, t) += Eqz;
##        Ex(I, J, K, t) += Eqx;
##        Ey(I, J, K, t) += Eqy;
##        Source_exist = 1;
##      end
##
####      disp("add charge");
##      if Source_exist == 0 && Source_end == 0
##        Source_exist = 1;   % need to turn on the source exist flag
##      end


    %% Source with assign E-field
    if Source_end == 0
      if t <  nt % fix((1/f)/dt)
        Source_exist = 1;
        Ex(red_pos(:,1), red_pos(:,2), fix(nz/2+th/2+2), t) = 10*exp(-0.5*((t-50)/(5e1/2.35482))^2.0); % exp(-0.5*((t-50)/(1e2/2.35482))^2.0); % sin(2*pi*f*t_real);
        disp("Source_ADD")
      else
        if Source_exist == 1
          Ez(PML+fix(0.5*nx_inner), PML+fix(0.5*ny_inner), fix(nz/2+th/2+2), t) = 0;
          Source_exist = 0;
          Source_end = 1;
          disp("Source_END")
        end
      end
    end



  % --- Hx split ---
  I = 2:nx; J = 1:ny; K = 1:nz;
  Hxy(I,J,K,t) = a_y_H(I,J,K) .* Hxy(I,J,K,t-1) - b_y_H(I,J,K) .* ...
      (Ez(I,J+1,K,t) - Ez(I,J,K,t)) / dy;
  Hxz(I,J,K,t) = a_z_H(I,J,K) .* Hxz(I,J,K,t-1) + b_z_H(I,J,K) .* ...
      (Ey(I,J,K+1,t) - Ey(I,J,K,t)) / dz;
  Hx(I,J,K,t)  = Hxy(I,J,K,t) + Hxz(I,J,K,t);

  % --- Hy split ---
  I = 1:nx; J = 2:ny; K = 1:nz;
  Hyx(I,J,K,t) = a_x_H(I,J,K) .* Hyx(I,J,K,t-1) + b_x_H(I,J,K) .* ...
      (Ez(I+1,J,K,t) - Ez(I,J,K,t)) / dx;
  Hyz(I,J,K,t) = a_z_H(I,J,K) .* Hyz(I,J,K,t-1) - b_z_H(I,J,K) .* ...
      (Ex(I,J,K+1,t) - Ex(I,J,K,t)) / dz;
  Hy(I,J,K,t)  = Hyx(I,J,K,t) + Hyz(I,J,K,t);

  % --- Hz split ---
  I = 1:nx; J = 1:ny; K = 2:nz;
  Hzx(I,J,K,t) = a_x_H(I,J,K) .* Hzx(I,J,K,t-1) - b_x_H(I,J,K) .* ...
      (Ey(I+1,J,K,t) - Ey(I,J,K,t)) / dx;
  Hzy(I,J,K,t) = a_y_H(I,J,K) .* Hzy(I,J,K,t-1) + b_y_H(I,J,K) .* ...
      (Ex(I,J+1,K,t) - Ex(I,J,K,t)) / dy;
  Hz(I,J,K,t)  = Hzx(I,J,K,t) + Hzy(I,J,K,t);

    if ( mod(t, ceil(nt/100)) == 0 )
        waitbar((t+1)/nt, wb);
    end
end



close(wb)

toc;

plot(Ez(PML+fix(0.4*nx_inner),PML+fix(0.8*ny_inner),fix(nz/2), :));

