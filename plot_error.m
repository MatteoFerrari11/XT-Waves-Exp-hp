function rate = plot_error(p_set,err,delta,mylegend,err_min,N,xlab,xlab_rate,mytitle,loc)

%Left: err(i,:) versus p_set. Right: err(i,:) versus p_set.^(1/delta(i)),
% with the least squares fit log(err) = c - rate(i) p^(1/delta(i)) for p >= 4
% and err >= err_min (dashed line)
%
%input:
% p_set --> polynomial degrees
%
% err --> errors, one row for each delta
%
% delta --> exponents 1/delta of the fits
%
% mylegend --> legend
%
% err_min --> errors below err_min are not used in the fits
%
% N --> number of the figure
%
% xlab, xlab_rate, mytitle --> labels and title
%
% loc --> location of the legend (default 'SouthWest')
%
%output:
% rate --> decay rates of the fits

if nargin < 10
    loc = 'SouthWest';
end

figure(N)
set(gcf,'Units','centimeters','Position',[2 2 32 12])
colors = lines(length(delta));
rate = zeros(length(delta),1);

subplot(1,2,1)
for i = 1 : length(delta)
    semilogy(p_set,err(i,:),'-d','Color',colors(i,:),'LineWidth',2);
    hold on
end
grid on
set(gca,'FontSize',14)
xlabel(xlab,'Interpreter','latex','FontSize',16)
ylabel('relative error','Interpreter','latex','FontSize',16)
title([mytitle ': error in $L^2(Q_T)$ vs ' xlab],'Interpreter','latex','FontSize',15)
legend(mylegend,'Interpreter','latex','Location',loc,'FontSize',14)

subplot(1,2,2)
for i = 1 : length(delta)
    x = p_set.^(1/delta(i));
    semilogy(x,err(i,:),'d','Color',colors(i,:),'LineWidth',2);
    hold on
    fit = p_set >= 4 & err(i,:) >= err_min;
    c = [ones(sum(fit),1) x(fit)'] \ log(err(i,fit))';
    rate(i) = -c(2);
    semilogy(x(fit),exp(c(1)+c(2)*x(fit)),'--','Color',colors(i,:),'LineWidth',1.5);
end
grid on
set(gca,'FontSize',14)
xlabel(xlab_rate,'Interpreter','latex','FontSize',16)
ylabel('relative error','Interpreter','latex','FontSize',16)
title([mytitle ': error in $L^2(Q_T)$ vs ' xlab_rate],'Interpreter','latex','FontSize',15)
drawnow
