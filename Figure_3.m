% Accompanying code for the Paper:
% "Exponential convergence of hp timestepping in space--time discretization
% of wave equations"
% Authors: M. Ferrari, I. Perugia, and C. Schwab
%
% This code generates Figure 3 in Example 2. It computes an
% approximate solution of the problem:
%
%     d^2_t U + d_xxxx U = 0,           x,t in Q_T = (0,L) x (0,T)
%     U(x,0) = u0(x), dt U(x,0) = 0,    x   in (0,L)
%     U = dx U = 0,                     x = 0, L
%
% L = T = 1, with u0 = B_sigma(.;0.15,0.85,0.3), sigma = 1/(delta_0-1), and
% exact solution U = sum_k (u0,W_k) cos(beta_k^2 t) W_k(x), truncated at K
% modes (see beam_modes.m),
%
% using the variational formulation for V = U - u0:
% find V with V(.,0) = 0 such that
%
%     (d_tt V, d_t W)_{L^2_e(Q_T)} + (d_t V(.,0), d_t W(.,0))_{L^2(0,L)}
%     + (dxx V, dxx d_t W)_{L^2_e(Q_T)} = - (dxx u0, dxx d_t W)_{L^2_e(Q_T)}
%
% for all W.
%
% The code employs C^1 splines of degree p_t in time and maximal regularity
% splines of degree p_x in space, and calculates the relative errors in
% L^2(Q_T). Since N_t is large, the linear system is solved by
% diagonalization of the spatial matrices (solver_eig.m).
%
% Note: the code is far from being optimized. It is very slow

clc
clear
close all
format long

T = 1; % Final time
L = 1; % Space interval [0,L]
N_t = 500; % Number of time intervals
r_t = 1; % Regularity splines in time
p_t_set = 2:16; % Degrees splines in time
N_x = 256; % Number of space intervals
p_x = 8; % Degree maximal regularity splines in space
Nq = 16; % Number of quadrature points in each space interval
K = 400; % Number of modes of the exact solution
delta_0_set = [1.25 1.5 2 3]; % Gevrey indices of the initial datum

knots_x = [zeros(p_x,1); linspace(0,L,N_x+1)'; ones(p_x,1)*L]';
siz_x = N_x+p_x;
M_x = mat_splines(N_x,p_x,p_x-1,0,0,knots_x,0,L); % (psi, psi)
B_x = mat_splines(N_x,p_x,p_x-1,2,2,knots_x,0,L); % (dxx psi, dxx psi)
M_x = sparse(M_x(3:end-2,3:end-2)); %clamped boundary conditions
B_x = sparse(B_x(3:end-2,3:end-2)); %clamped boundary conditions

x = ((0:N_x)/N_x)*L;
[~,beta] = beam_modes(0.5,K,0);

err_L2 = zeros(length(delta_0_set),length(p_t_set));

for i_d = 1 : length(delta_0_set)

    delta_0 = delta_0_set(i_d)
    u0 = @(x,k) bump(x,0.15,0.85,0.3,1/(delta_0-1),k);

    c = zeros(K,1); % (u0, W_k)
    for k_x = 1 : N_x
        [xs_x,ws_x] = lgwt(16,x(k_x),x(k_x+1));
        c = c + beam_modes(xs_x,K,0)'*(u0(xs_x,0).*ws_x);
    end
    c(2:2:end) = 0; % u0 is symmetric with respect to x = L/2
    U = @(x,t) beam_modes(x,K,0)*(c.*cos(beta'.^2*t));

    F_x_0 = load_vector(N_x,p_x,p_x-1,2,knots_x,L,@(x) u0(x,2),Inf,1,Nq); % (u0'', psi'')
    F_x_0 = F_x_0(3:end-2);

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

        U_app_coeff = solver_eig(B_t+P_t,M_t,M_x,B_x,F);
        U_app_coeff = [zeros(2,siz_t); zeros(siz_x-4,1) U_app_coeff; zeros(2,siz_t)];

        err_L2(i_d,i_p) = err_L2_1D(U_app_coeff,p_x,knots_x,N_x,L,p_t,knots_t,N_t,T,U,@(x) u0(x,0),1,p_x+4);

    end
end
[p_t_set; err_L2]

mylegend = cell(1,length(delta_0_set));
for i_d = 1 : length(delta_0_set)
    mylegend{i_d} = ['$\delta_0 = ' num2str(delta_0_set(i_d)) '$'];
end
rate = plot_error(p_t_set,err_L2,2*delta_0_set,mylegend,1e-11,3,'$p_t$','$p_t^{1/(2\delta_0)}$','Example 2, $m=2$','NorthEast');
