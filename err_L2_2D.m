function err_L2 = err_L2_2D(U_app_coeff,p_x,knots_x,N_x,L,p_t,knots_t,N_t,T,phi,g)

%Relative error ||U - U_h||_{L^2(Q_T)} / ||U||_{L^2(Q_T)} in Omega = (0,L)^2
% for U(x,y,t) = Phi(x,y) g(t), Phi(x,y) = phi(x) phi(y)
%
% With Pi_h the L^2(Omega) projection onto the splines in space,
%   ||U - U_h||^2 = ||Phi - Pi_h Phi||^2_{L^2(Omega)} ||g||^2_{L^2(0,T)} + ||Pi_h Phi g - U_h||^2,
% where Pi_h Phi = pi_h phi(x) pi_h phi(y), pi_h the 1D L^2 projection, and
%   ||Phi - Pi_h Phi||^2_{L^2(Omega)} = ||phi - pi_h phi||^2 (||phi||^2 + ||pi_h phi||^2)
%
%input:
% U_app_coeff --> coefficients of U_h without the boundary and the initial
% degrees of freedom ((siz_x-2)^2 x (siz_t-1))
%
% p_x, knots_x, N_x, L --> splines in space in (0,L)
%
% p_t, knots_t, N_t, T --> splines in time in (0,T)
%
% phi, g --> function handles phi(x,k), g(t,k) (k-th derivative)
%
%output:
% err_L2 --> relative error in L^2(Q_T)

M_x = mat_splines(N_x,p_x,p_x-1,0,0,knots_x,0,L);
M_x = sparse(M_x(2:end-1,2:end-1));
f_0 = load_vector(N_x,p_x,p_x-1,0,knots_x,L,@(x) phi(x,0),Inf,1,16);
c_0 = M_x\f_0(2:end-1); % coefficients of pi_h phi
P = c_0*c_0'; % coefficients of Pi_h Phi
n = length(c_0);

x = ((0:N_x)/N_x)*L;
xq = [];
wxq = [];
for k_x = 1 : N_x
    [xs_x,ws_x] = lgwt(p_x+4,x(k_x),x(k_x+1));
    xq = [xq; xs_x];
    wxq = [wxq; ws_x];
end
phi_x = eval_splines(p_x,knots_x,xq,0);
pi_phi = phi_x(:,2:end-1)*c_0;
norm_phi = sum(wxq.*phi(xq,0).^2);
err_x = sum(wxq.*(phi(xq,0)-pi_phi).^2)*(norm_phi + sum(wxq.*pi_phi.^2));

t = ((0:2*N_t)/(2*N_t))*T;
err_t = 0;
norm_g = 0;
for k_t = 1 : 2*N_t
    [xs_t,ws_t] = lgwt(24,t(k_t),t(k_t+1));
    phi_t = eval_splines(p_t,knots_t,xs_t,0);
    phi_t = phi_t(:,2:end);
    for i_q = 1 : 24
        E = P*g(xs_t(i_q),0) - reshape(U_app_coeff*phi_t(i_q,:)',n,n);
        err_t = err_t + ws_t(i_q)*sum(sum(E.*(M_x*E*M_x)));
        norm_g = norm_g + ws_t(i_q)*g(xs_t(i_q),0)^2;
    end
end

err_L2 = sqrt((err_x*norm_g + err_t)/(norm_phi^2*norm_g));
