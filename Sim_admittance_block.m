%% ====== 导纳控制 / ADM ======
function [x_cmd, v_cmd] = Sim_admittance_block(x_ref, v_ref, a_ref, F_ext, adm, dt, reset)
if nargin < 7 || isempty(reset)
    reset = false;
end

n = numel(x_ref);
persistent e edot initialized
if isempty(initialized) || reset || isempty(e) || numel(e) ~= n
    e = zeros(n,1);
    edot = zeros(n,1);
    initialized = true;
end

Md = sac_adm_make_matrix(adm.Md, n);
Dd = sac_adm_make_matrix(adm.Dd, n);
Kd = sac_adm_make_matrix(adm.Kd, n);

e_dd = Md \ (F_ext(:) - Dd*edot - Kd*e);
edot = edot + e_dd * dt;
e = e + edot * dt;

if isfield(adm, 'sat_edot') && ~isempty(adm.sat_edot)
    edot = sac_adm_clamp_vec(edot, adm.sat_edot);
end
if isfield(adm, 'sat_e') && ~isempty(adm.sat_e)
    e = sac_adm_clamp_vec(e, adm.sat_e);
end

x_cmd = x_ref(:) + e;
v_cmd = v_ref(:) + edot;
end

function M = sac_adm_make_matrix(Min, n)
if isscalar(Min)
    M = eye(n) * Min;
elseif isvector(Min)
    M = diag(Min(:));
else
    M = Min;
end
end

function v = sac_adm_clamp_vec(v, lim)
if isempty(lim)
    return;
end
if isscalar(lim)
    v = max(min(v, lim), -lim);
else
    lim = lim(:);
    v = max(min(v, lim), -lim);
end
end
