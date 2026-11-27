% Accompanying code for the Paper:
% "Exponential convergence of hp timestepping in space--time discretization
% of wave equations"
% Authors: M. Ferrari, I. Perugia, and C. Schwab
%
% This code generates Figure 1 in Example 1. It computes an approximate
% solution of the wave problem:
%
%     d^2_t U - Delta U = F,      x,t in Q_T = Omega x (0,T)
%     U(x,0) = dt U(x,0) = 0,     x   in Omega
%     U(x,t) = 0,                 x,t in partial Omega x (0,T)
%
% Omega = (0,1)^2, T = 1, with exact solution U(x,y,t) = phi(x) phi(y) g(t),
% phi = B_1(.;0.15,0.85,0.3) and g = B_sigma(.;0.15,0.85,0.3), sigma = 1/(delta_F-1),
%
% using the variational formulation: find U such that
%
%     (d_tt U, d_t W)_{L^2_e(Q_T)} + (d_t U(.,0), d_t W(.,0))_{L^2(Omega)}
%     + (nabla U, nabla d_t W)_{L^2_e(Q_T)} = (F, d_t W)_{L^2_e(Q_T)}
%
% for all W.
%
% The code employs C^1 splines of degree p_t in time and tensor-product
% maximal regularity splines of degree p_x in space, solves the linear
% system with Algorithm 1, and calculates the relative errors in L^2(Q_T).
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
N_sub = 16; % Number of subintervals for the quadrature of the source
Nq_sub = 20; % Number of quadrature points in each subinterval
p_t_set = 2:16; % Degrees splines in time
N_x = 512; % Number of space intervals in each direction
p_x = 8; % Degree maximal regularity splines in space
Nq = 16; % Number of quadrature points in each space interval
delta_F_set = [1.25 1.5 2 3]; % Gevrey indices of the source in time

phi = @(x,k) bump(x,0.15,0.85,0.3,1,k);

knots_x = [zeros(p_x,1); linspace(0,L,N_x+1)'; ones(p_x,1)*L]';
M_x = mat_splines(N_x,p_x,p_x-1,0,0,knots_x,0,L); % (psi, psi)
B_x = mat_splines(N_x,p_x,p_x-1,1,1,knots_x,0,L); % (dx psi, dx psi)
M_x = sparse(M_x(2:end-1,2:end-1)); %zero boundary conditions
B_x = sparse(B_x(2:end-1,2:end-1)); %zero boundary conditions

F_x_1 = load_vector(N_x,p_x,p_x-1,0,knots_x,L,@(x) phi(x,0),Inf,1,Nq); % (phi, psi)
F_x_2 = load_vector(N_x,p_x,p_x-1,0,knots_x,L,@(x) phi(x,2),Inf,1,Nq); % (phi'', psi)
F_x_1 = F_x_1(2:end-1);
F_x_2 = F_x_2(2:end-1);
F_xy_1 = kron(F_x_1,F_x_1); % (Phi, psi_i psi_j)
F_xy_2 = kron(F_x_1,F_x_2) + kron(F_x_2,F_x_1); % (Delta Phi, psi_i psi_j)

err_L2 = zeros(length(delta_F_set),length(p_t_set));

for i_d = 1 : length(delta_F_set)

    delta_F = delta_F_set(i_d)
    g = @(t,k) bump(t,0.15,0.85,0.3,1/(delta_F-1),k);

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

        F_t_1 = load_vector(N_t,p_t,r_t,1,knots_t,T,@(t) g(t,2),T,N_sub,Nq_sub); % (g'', dt phi e^{-./T})
        F_t_2 = load_vector(N_t,p_t,r_t,1,knots_t,T,@(t) g(t,0),T,N_sub,Nq_sub); % (g, dt phi e^{-./T})
        F = F_xy_1*F_t_1(2:end)' - F_xy_2*F_t_2(2:end)';

        U_app_coeff = solver_2D(B_t+P_t,M_t,M_x,B_x,F);

        err_L2(i_d,i_p) = err_L2_2D(U_app_coeff,p_x,knots_x,N_x,L,p_t,knots_t,N_t,T,phi,g);

    end
end
[p_t_set; err_L2]

mylegend = cell(1,length(delta_F_set));
for i_d = 1 : length(delta_F_set)
    mylegend{i_d} = ['$\delta_F = ' num2str(delta_F_set(i_d)) '$'];
end
rate = plot_error(p_t_set,err_L2,delta_F_set,mylegend,1e-11,1,'$p_t$','$p_t^{1/\delta_F}$','Example 1, $n=2$');
