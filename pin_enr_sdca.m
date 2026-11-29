function [W,B,obj_history,err_history] = pin_enr_sdca(X,Y,C,lambda,tau,gamma,tol,max_iter)
% pin_ENR: Sparse elastic_net multi_label RankSVM with pinball loss
% SDCA solver, no FLER screening
[n,m] = size(X);
Q = size(Y,2);
W = zeros(m,Q);  % m ¡Á Q weight matrix each label w_k
B = zeros(1,Q);  % bias for each label

obj_history = []; err_history = [];

for k_iter = 1:max_iter
    W_old = W; B_old = B;
    %% SDCA: random dual coordinate update over all samples
    idx_rand = randperm(n);
    for s = 1:n
        i = idx_rand(s);
        xi = X(i,:);
        yi = Y(i,:);
        Y_i = find(yi ==1);
        Ybar_i = find(yi ==0);
        vi = length(Y_i)*length(Ybar_i);
        if vi ==0, continue; end

        %% loop all label_pair p ¡Ê Y_i, q ¡Ê Ybar_i
        for p = Y_i
            for q = Ybar_i
                t_ipq = 1 - ((W(:,p)-W(:,q))'*xi' + (B(p)-B(q)));
                %% smoothed pinball loss gradient
                d_ell = smooth_pinball_deriv(t_ipq,tau,gamma);
                % dual variable update (simplified SDCA step)
                eta_step = 1.0/(C+1/gamma);
                delta_theta = eta_step * (-d_ell);

                W(:,p) = W(:,p) + delta_theta * xi';
                W(:,q) = W(:,q) - delta_theta * xi';
                B(p) = B(p)+delta_theta;
                B(q) = B(q)-delta_theta;
            end
        end
    end
    %% Elastic_net proximal: L1 soft_threshold + L2 shrink
    for k =1:Q
        for j =1:m
            wj = W(j,k);
            wj = sign(wj)*max(abs(wj)-lambda/C,0)/(1+1/C);
            W(j,k)=wj;
        end
    end

    %% compute primal objective
    fval = compute_pin_enr_obj(X,Y,W,B,C,lambda,tau,gamma);
    obj_history(end+1)=fval;
    if(k_iter>1)
        rel_err = abs(obj_history(end)-obj_history(end-1))/(1+abs(obj_history(end-1)));
    else
        rel_err =1.0;
    end
    err_history(end+1)=rel_err;

    if(mod(k_iter,5)==0)
        fprintf('iter=%d obj=%.6f rel_err=%.4e\n',k_iter,fval,rel_err);
    end
    if(rel_err < tol)
        fprintf('pin_ENR converged iter=%d rel_err=%.4e < tol=%.3f\n',k_iter,rel_err,tol);
        break;
    end
end
end

%% smoothed pinball loss derivative
function dval = smooth_pinball_deriv(z,tau,gamma)
if(z < 0)
    dval = -tau;
elseif(z >=0 && z <= gamma)
    dval = (2*z + tau*(2*z -2*gamma))/(2*gamma);
else
    dval = 1;
end
end

%% primal objective function pin_ENR
function fval = compute_pin_enr_obj(X,Y,W,B,C,lambda,tau,gamma)
[n,~]=size(X); Q=size(Y,2);
loss_sum =0;
for i=1:n
    xi = X(i,:); yi=Y(i,:);
    Y_i = find(yi==1); Ybar_i = find(yi==0);
    vi = length(Y_i)*length(Ybar_i);
    if vi ==0, continue; end
    for p = Y_i
        for q = Ybar_i
            t_ipq = 1 - ((W(:,p)-W(:,q))'*xi' + B(p)-B(q));
            loss_sum = loss_sum + smooth_pinball(t_ipq,tau,gamma)/vi;
        end
    end
end
loss_avg = loss_sum / n;
reg_l2 = 0.5*C * sum(vecnorm(W,2,1).^2);
reg_l1 = lambda * sum(sum(abs(W)));
fval = loss_avg + reg_l2 + reg_l1;
end

%% smoothed pinball loss value
function val = smooth_pinball(z,tau,gamma)
if(z <0)
    val = -tau*(z - gamma/2);
elseif(z>=0 && z <=gamma)
    val = (z^2 + tau*(z-gamma)^2)/(2*gamma);
else
    val = z - gamma/2;
end
end
