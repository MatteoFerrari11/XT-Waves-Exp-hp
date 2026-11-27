% Accompanying code for the Paper:
% "Exponential convergence of hp timestepping in space--time discretization
% of wave equations"
% Authors: M. Ferrari, I. Perugia, and C. Schwab
%
% This code generates Figure 4 in Example 3. It computes an approximate
% solution of the wave problem:
%
%     d^2_t U - d_xx U = F,             x,t in Q_T = (0,L) x (0,T)
%     U(x,0) = u0(x), dt U(x,0) = 0,    x   in (0,L)
%     U(0,t) = U(L,t) = 0,              t   in (0,T)
%
% L = T = 1, with F = A_F (phi g'' - phi'' g), phi = g = B_sigmaF(.;0.15,0.85,0.3),
% u0 = B_sigma0(.;0.15,0.85,0.3), sigmaF = 1/(delta_F-1), sigma0 = 1/(delta_0-1),
% and exact solution U = A_F phi(x) g(t) + (d'Alembert's solution with datum u0),
%
% using the variational formulation for V = U - u0:
% find V with V(.,0) = 0 such that
%
%     (d_tt V, d_t W)_{L^2_e(Q_T)} + (d_t V(.,0), d_t W(.,0))_{L^2(0,L)}
%     + (dx V, dx d_t W)_{L^2_e(Q_T)} = (F, d_t W)_{L^2_e(Q_T)} - (dx u0, dx d_t W)_{L^2_e(Q_T)}
%
% for all W, where (U,V)_{L^2_e(Q_T)} = (U,V e^{-./T})_{L^2(Q_T)}.
%
% The code employs C^1 splines of degree p in time and C^0 piecewise
% polynomials of degree p in space, solves the linear system with
% Algorithm 1, and calculates the relative errors in L^2(Q_T).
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
N_x = 10; % Number of space intervals
r_x = 0; % Regularity splines in space
p_set = 2:16; % Degrees splines in space and time p_x = p_t = p
A_F = 10; % Amplitude of the source
delta_pairs = [1.5 1.5; 1.5 2; 2 1.5; 2 2]; % Gevrey indices (delta_0, delta_F)

err_L2 = zeros(size(delta_pairs,1),length(p_set));

for i_d = 1 : size(delta_pairs,1)

    delta_0 = delta_pairs(i_d,1)
    delta_F = delta_pairs(i_d,2)
    phi = @(x,k) bump(x,0.15,0.85,0.3,1/(delta_F-1),k);
    g = @(t,k) A_F*bump(t,0.15,0.85,0.3,1/(delta_F-1),k);
    u0 = @(x,k) bump(x,0.15,0.85,0.3,1/(delta_0-1),k);
    u0_odd = @(s) (mod(s,2) <= 1).*u0(mod(s,2),0) - (mod(s,2) > 1).*u0(2-mod(s,2),0);
    U = @(x,t) phi(x,0)*g(t,0) + 0.5*(u0_odd(x-t)+u0_odd(x+t));

    for i_p = 1 : length(p_set)

        p = p_set(i_p);

        knots_x = [zeros(r_x+1,1); repelem(linspace(0,L,N_x+1),p-r_x)'; ones(r_x+1,1)*L]';
        siz_x = N_x*(p-r_x)+r_x+1;
        M_x = mat_splines(N_x,p,r_x,0,0,knots_x,0,L); % (psi, psi)
        B_x = mat_splines(N_x,p,r_x,1,1,knots_x,0,L); % (dx psi, dx psi)
        M_x = sparse(M_x(2:end-1,2:end-1)); %zero boundary conditions
        B_x = sparse(B_x(2:end-1,2:end-1)); %zero boundary conditions

        F_x_1 = load_vector(N_x,p,r_x,0,knots_x,L,@(x) phi(x,0),Inf,N_sub,Nq_sub); % (phi, psi)
        F_x_2 = load_vector(N_x,p,r_x,0,knots_x,L,@(x) phi(x,2),Inf,N_sub,Nq_sub); % (phi'', psi)
        F_x_0 = load_vector(N_x,p,r_x,1,knots_x,L,@(x) u0(x,1),Inf,N_sub,Nq_sub); % (u0', psi')
        F_x_1 = F_x_1(2:end-1);
        F_x_2 = F_x_2(2:end-1);
        F_x_0 = F_x_0(2:end-1);

        knots_t = [zeros(r_t+1,1); repelem(linspace(0,T,N_t+1),p-r_t)'; ones(r_t+1,1)*T]';
        siz_t = N_t*(p-r_t)+r_t+1;
        B_t = mat_splines_exp(N_t,p,r_t,2,1,knots_t,T); % (dt^2 phi, dt phi e^{-./T})
        M_t = mat_splines_exp(N_t,p,r_t,0,1,knots_t,T); % (phi, dt phi e^{-./T})
        P_t = sparse(siz_t,siz_t); % dt phi(0) dt phi(0)
        for jj_1 = 1:p+1
            for jj_2 = 1:p+1
                P_t(jj_1,jj_2) = sp_and_der(p,knots_t,jj_1-1,eps,1)*sp_and_der(p,knots_t,jj_2-1,eps,1);
            end
        end
        B_t = B_t(2:end,2:end); %zero initial condition
        M_t = M_t(2:end,2:end); %zero initial condition
        P_t = P_t(2:end,2:end); %zero initial condition

        F_t_1 = load_vector(N_t,p,r_t,1,knots_t,T,@(t) g(t,2),T,N_sub,Nq_sub); % (g'', dt phi e^{-./T})
        F_t_2 = load_vector(N_t,p,r_t,1,knots_t,T,@(t) g(t,0),T,N_sub,Nq_sub); % (g, dt phi e^{-./T})
        F_t_0 = load_vector(N_t,p,r_t,1,knots_t,T,@(t) 1+0*t,T,1,p+10); % (1, dt phi e^{-./T})
        F = F_x_1*F_t_1(2:end)' - F_x_2*F_t_2(2:end)' - F_x_0*F_t_0(2:end)';

        U_app_coeff = solver(B_t+P_t,M_t,M_x,B_x,F);
        U_app_coeff = [zeros(1,siz_t); zeros(siz_x-2,1) U_app_coeff; zeros(1,siz_t)];

        err_L2(i_d,i_p) = err_L2_1D(U_app_coeff,p,knots_x,N_x,L,p,knots_t,N_t,T,U,@(x) u0(x,0),8,24);

    end
end
[p_set; err_L2]

mylegend = cell(1,size(delta_pairs,1));
for i_d = 1 : size(delta_pairs,1)
    mylegend{i_d} = ['$(\delta_0,\delta_F) = (' num2str(delta_pairs(i_d,1)) ',' num2str(delta_pairs(i_d,2)) ')$'];
end
rate = plot_error(p_set,err_L2,max(delta_pairs,[],2)',mylegend,1e-11,4,'$p$','$p^{1/\max\{\delta_0,\delta_F\}}$','Example 3, $p_x=p_t=p$');
