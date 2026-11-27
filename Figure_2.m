% Accompanying code for the Paper:
% "Exponential convergence of hp timestepping in space--time discretization
% of wave equations"
% Authors: M. Ferrari, I. Perugia, and C. Schwab
%
% This code generates Figure 2 (Example 2 with m = 1). It computes an
% approximate solution of the wave problem:
%
%     d^2_t U - d_xx U = 0,             x,t in Q_T = (0,L) x (0,T)
%     U(x,0) = u0(x), dt U(x,0) = 0,    x   in (0,L)
%     U(0,t) = U(L,t) = 0,              t   in (0,T)
%
% L = T = 1, with u0 = B_sigma(.;0.15,0.85,0.3), sigma = 1/(delta_0-1), and
% exact solution given by d'Alembert's formula,
%
% using the variational formulation for V = U - u0:
% find V with V(.,0) = 0 such that
%
%     (d_tt V, d_t W)_{L^2_e(Q_T)} + (d_t V(.,0), d_t W(.,0))_{L^2(0,L)}
%     + (dx V, dx d_t W)_{L^2_e(Q_T)} = - (dx u0, dx d_t W)_{L^2_e(Q_T)}
%
% for all W.
%
% The code employs C^1 splines of degree p_t in time and maximal regularity
% splines of degree p_x in space, solves the linear system with Algorithm 1,
% and calculates the relative errors in L^2(Q_T).
%
% Note: the code is far from being optimized. It is slow

clc
clear
close all
format long

T = 1; % Final time
L = 1; % Space interval [0,L]
N_t = 10; % Number of time intervals
r_t = 1; % Regularity splines in time
p_t_set = 2:16; % Degrees splines in time
N_x = 1024; % Number of space intervals
p_x = 8; % Degree maximal regularity splines in space
Nq = 16; % Number of quadrature points in each space interval
delta_0_set = [1.25 1.5 2 3]; % Gevrey indices of the initial datum

knots_x = [zeros(p_x,1); linspace(0,L,N_x+1)'; ones(p_x,1)*L]';
siz_x = N_x+p_x;
M_x = mat_splines(N_x,p_x,p_x-1,0,0,knots_x,0,L); % (psi, psi)
B_x = mat_splines(N_x,p_x,p_x-1,1,1,knots_x,0,L); % (dx psi, dx psi)
M_x = sparse(M_x(2:end-1,2:end-1)); %zero boundary conditions
B_x = sparse(B_x(2:end-1,2:end-1)); %zero boundary conditions

err_L2 = zeros(length(delta_0_set),length(p_t_set));

for i_d = 1 : length(delta_0_set)

    delta_0 = delta_0_set(i_d)
    u0 = @(x,k) bump(x,0.15,0.85,0.3,1/(delta_0-1),k);
    u0_odd = @(s) (mod(s,2) <= 1).*u0(mod(s,2),0) - (mod(s,2) > 1).*u0(2-mod(s,2),0);
    U = @(x,t) 0.5*(u0_odd(x-t)+u0_odd(x+t));

    F_x_0 = load_vector(N_x,p_x,p_x-1,1,knots_x,L,@(x) u0(x,1),Inf,1,Nq); % (u0', psi')
    F_x_0 = F_x_0(2:end-1);

    for i_p = 1 : length(p_t_set)

        p_t = p_t_set(i_p);

        knots_t = [zeros(r_t+1,1); repelem(linspace(0,T,N_t+1),p_t-r_t)'; ones(r_t+1,1)*T]';
        siz_t = N_t*(p_t-r_t)+r_t+1;
        B_t = mat_splines_exp(N_t,p_t,r_t,2,1,knots_t,T); % (dt^2 phi, dt phi e^{-./T})
        M_t = mat_splines_exp(N_t,p_t,r_t,0,1,knots_t,T); % (phi, dt phi e^{-./T})
        P_t = sparse(siz_t,siz_t); % dt phi(0) dt phi(0)
        for jj_1 = 1:p_t+1
            for jj_2 = 1:p_t+1
                P_t(jj_1,jj_2) = sp_and_der(p_t,knots_t,jj_1-1,eps,1)*sp_and_der(p_t,knots_t,jj_2-1,eps,1);
            end
        end
        B_t = B_t(2:end,2:end); %zero initial condition
        M_t = M_t(2:end,2:end); %zero initial condition
        P_t = P_t(2:end,2:end); %zero initial condition

        F_t_0 = load_vector(N_t,p_t,r_t,1,knots_t,T,@(t) 1+0*t,T,1,p_t+10); % (1, dt phi e^{-./T})
        F = - F_x_0*F_t_0(2:end)';

        U_app_coeff = solver(B_t+P_t,M_t,M_x,B_x,F);
        U_app_coeff = [zeros(1,siz_t); zeros(siz_x-2,1) U_app_coeff; zeros(1,siz_t)];

        err_L2(i_d,i_p) = err_L2_1D(U_app_coeff,p_x,knots_x,N_x,L,p_t,knots_t,N_t,T,U,@(x) u0(x,0),1,p_x+4);

    end
end
[p_t_set; err_L2]

mylegend = cell(1,length(delta_0_set));
for i_d = 1 : length(delta_0_set)
    mylegend{i_d} = ['$\delta_0 = ' num2str(delta_0_set(i_d)) '$'];
end
rate = plot_error(p_t_set,err_L2,delta_0_set,mylegend,1e-11,2,'$p_t$','$p_t^{1/\delta_0}$','Example 2, $m=1$');
