function err_L2 = err_L2_1D(U_app_coeff,p_x,knots_x,N_x,L,p_t,knots_t,N_t,T,U,U0,N_sub_x,Nq_x)

%Relative error ||U - U_h - U0||_{L^2(Q_T)} / ||U||_{L^2(Q_T)}
%
%input:
% U_app_coeff --> coefficients of U_h (siz_x x siz_t)
%
% p_x, knots_x, N_x, L --> splines in space in (0,L)
%
% p_t, knots_t, N_t, T --> splines in time in (0,T)
%
% U(x,t) --> exact solution on the grid of the column vector x and the row vector t
%
% U0(x) --> initial datum
%
% N_sub_x, Nq_x --> each space interval is split into N_sub_x subintervals
% with Nq_x quadrature points; in time, 24 points on each half interval
%
%output:
% err_L2 --> relative error in L^2(Q_T)

x = ((0:N_x*N_sub_x)/(N_x*N_sub_x))*L;
xq = [];
wxq = [];
for k_x = 1 : N_x*N_sub_x
    [xs_x,ws_x] = lgwt(Nq_x,x(k_x),x(k_x+1));
    xq = [xq; xs_x];
    wxq = [wxq; ws_x];
end
phi_x = eval_splines(p_x,knots_x,xq,0);

t = ((0:2*N_t)/(2*N_t))*T;
err_L2 = 0;
norm_U = 0;
for k_t = 1 : 2*N_t
    [xs_t,ws_t] = lgwt(24,t(k_t),t(k_t+1));
    phi_t = eval_splines(p_t,knots_t,xs_t,0);
    U_app = phi_x*(U_app_coeff*phi_t') + U0(xq);
    U_ex = U(xq,xs_t');
    W = wxq*ws_t';
    err_L2 = err_L2 + sum(sum(W.*(U_app-U_ex).^2));
    norm_U = norm_U + sum(sum(W.*U_ex.^2));
end

err_L2 = sqrt(err_L2/norm_U);
