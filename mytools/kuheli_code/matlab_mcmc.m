function out = Bayesian_MCMC(vM, opts)
% Exact Bayesian inference for the latent model
%
% v_{i,t} = (1-alpha) v_{i,t-1} + alpha mu_i + xi_{i,t},
% xi_{i,t} ~ N(0, sigma_xi^2)
%
% y_{i,t} = v_{i,t} + eta_{i,t},
% eta_{i,t} ~ N(0, sigma_meas^2)
%
% using the exact Kalman-filter likelihood.
%
% Parameter vector:
% par = [mu_1 ... mu_N, sig_xi, al, mu_epsilon, sig_epsilon, sig_meas]
%
% Prior:
% mu_i | mu0, sig0 ~ N(mu_epsilon, sig_epsilon^2)
%
% Notes:
% - zeros in vM are treated as padding by default
% - posterior mean of the retained MCMC samples is the Bayes estimator
% - alpha is restricted by default to (0,1); if you want the full
% stationary range, set opts.alphaMax = 2 - 1e-9

    if nargin < 2
        opts = struct();
    end

    % ---------------- Defaults ----------------
    if ~isfield(opts,'nIter'), opts.nIter = 60000; end
    if ~isfield(opts,'burnin'), opts.burnin = 20000; end
    if ~isfield(opts,'thin'), opts.thin = 10; end
    if ~isfield(opts,'seed'), opts.seed = 1; end
    if ~isfield(opts,'adaptEvery'), opts.adaptEvery = 50; end
    if ~isfield(opts,'targetAccept'), opts.targetAccept = 0.30; end
    if ~isfield(opts,'verbose'), opts.verbose = true; end
    if ~isfield(opts,'printEvery'), opts.printEvery = 5000; end
    if ~isfield(opts,'doMAP'), opts.doMAP = false; end
    if ~isfield(opts,'zeroIsPadding'),opts.zeroIsPadding = true; end
    if ~isfield(opts,'alphaMax'), opts.alphaMax = 2 - 1e-9; end
    if ~isfield(opts,'useMAPinit'), opts.useMAPinit = true; end

    rng(opts.seed);

    % ---------------- Extract lineages ----------------
    N = size(vM, 1);
    vCell = cell(N,1);

    for i = 1:N
        vi = vM(i,:);
        if opts.zeroIsPadding
            vi = vi(vi ~= 0);
        else
            vi = vi(~isnan(vi));
        end
        if isempty(vi)
            error('Lineage %d has no usable data.', i);
        end
        vCell{i} = vi(:).'; % row vector
    end

    % all observed values
    if opts.zeroIsPadding
        vAll = vM(vM ~= 0);
    else
        vAll = vM(~isnan(vM));
    end
    vAll = vAll(:);

    if isempty(vAll)
        error('No usable observations found in vM.');
    end

    mAll = mean(vAll);
    sAll = std(vAll);
    if ~isfinite(sAll) || sAll <= 0
        sAll = max(1e-6, 0.1 * max(1, abs(mAll)));
    end

    % ---------------- Initial values ----------------
    muInit = zeros(1,N);
    for i = 1:N
        muInit(i) = mean(vCell{i});
    end

    mu0Init = mean(muInit);
    sig0Init = std(muInit);
    if ~isfinite(sig0Init) || sig0Init <= 0
        sig0Init = max(1e-6, 0.5*sAll);
    end

    sigXiInit = max(1e-6, 0.5*sAll);
    sigMeasInit = max(1e-6, 0.5*sAll);
    alInit = 0.5;

    % ---------------- Bounds ----------------
    % You can override these by passing opts.lb / opts.ub / opts.par0.
    epsPos = 1e-9;
    epsA = 1e-9;

    dataMin = min(vAll);
    dataMax = max(vAll);
    span = max(sAll, (dataMax - dataMin)/4);
    if ~isfinite(span) || span <= 0
        span = max(1e-3, abs(mAll));
    end

    lbMu = max(epsPos, dataMin - 3*span);
    ubMu = dataMax + 3*span;
    if ubMu <= lbMu
        ubMu = lbMu + max(1, abs(lbMu));
    end

    lbSig = epsPos;
    ubSig = max(10*sAll, 10*epsPos);%2*sAll;%

    alphaMax = 2;%min(opts.alphaMax, 2 - epsA);%
    if alphaMax <= epsA
        error('opts.alphaMax must be > 0 and < 2.');
    end

    % lb = [lbMu*ones(1,N), lbSig, epsA, lbMu, lbSig, 0.05];
    % ub = [ubMu*ones(1,N), ubSig, alphaMax, ubMu, ubSig, 0.1];

    lb = [lbMu*ones(1,N), lbSig, epsA, lbMu, lbSig, lbSig];
    ub = [ubMu*ones(1,N), ubSig, alphaMax, ubMu, ubSig, ubSig];

    par0 = [muInit, sigXiInit, alInit, mu0Init, sig0Init, sigMeasInit];

    if isfield(opts,'lb')
        if numel(opts.lb) ~= numel(lb)
            error('opts.lb has wrong length.');
        end
        lb = opts.lb(:).';
    end
    if isfield(opts,'ub')
        if numel(opts.ub) ~= numel(ub)
            error('opts.ub has wrong length.');
        end
        ub = opts.ub(:).';
    end
    if isfield(opts,'par0')
        if numel(opts.par0) ~= numel(par0)
            error('opts.par0 has wrong length.');
        end
        par0 = opts.par0(:).';
    end

    % clamp initial point inside bounds
    par0 = min(max(par0, lb + 1e-12*(ub-lb)), ub - 1e-12*(ub-lb));

    D = numel(par0);

    % ---------------- Negative log-posterior ----------------
    function nlp = objfun(par)
        % parameters
        mu = par(1:N);
        sig_xi = par(N+1);
        alpha = par(N+2);
        mu_epsilon = par(N+3);
        sig_epsilon = par(N+4);
        sig_meas = par(N+5);

        % hard checks
        if any(~isfinite(par))
            nlp = 1e300; return;
        end
        if sig_xi <= 0 || sig_epsilon <= 0 || sig_meas <= 0
            nlp = 1e300; return;
        end
        if alpha <= 0 || alpha >= 2
            nlp = 1e300; return;
        end

        phi = 1 - alpha;
        Q = sig_xi^2;
        R = sig_meas^2;

        denom = alpha * (2 - alpha); % = 1 - phi^2
        if denom <= 0
            nlp = 1e300; return;
        end

        % stationary prior variance for latent state
        P0 = Q / denom;
        if ~isfinite(P0) || P0 <= 0
            nlp = 1e300; return;
        end

        % exact Kalman-filter negative log-likelihood
        nll = 0;
        for iLineage = 1:N
            y = vCell{iLineage};
            mu_i = mu(iLineage);

            % prior/prediction for first latent state
            a = mu_i; % E[v_1]
            P = P0; % Var[v_1]

            for t = 1:numel(y)
                % one-step predictive distribution for y_t
                S = P + R; % Var[y_t | past]
                if ~isfinite(S) || S <= 0
                    nlp = 1e300; return;
                end

                nu = y(t) - a; % innovation

                % contribution to negative log-likelihood
                nll = nll + 0.5*log(2*pi*S) + 0.5*(nu^2)/S;

                % Kalman update
                K = P / S;
                m = a + K*nu; % filtered mean of latent state
                C = (1 - K) * P; % filtered variance
                C = max(C, 1e-15);

                % next-step prediction for latent state
                a = mu_i + phi*(m - mu_i);
                P = phi^2 * C + Q;
                P = max(P, 1e-15);
            end
        end

        % hierarchical prior on lineage means:
        % mu_i | mu0, sig0 ~ N(mu0, sig0^2)
        prior_mu = N*log(sig_epsilon) + 0.5*sum((mu - mu_epsilon).^2) / (sig_epsilon^2);

        % Uniform-within-bounds prior on the remaining parameters
        nlp = nll + prior_mu;

        if ~isfinite(nlp)
            nlp = 1e300;
        end
    end

    % ---------------- MCMC settings ----------------
    nIter = opts.nIter;
    burnin = opts.burnin;
    thin = opts.thin;

    nKeep = floor((nIter - burnin) / thin);
    if nKeep <= 0
        error('Need (nIter - burnin) / thin >= 1.');
    end

    % Proposal step sizes
    steps = 0.05 * (ub - lb);
    steps(steps <= 0) = 0.01;

    if isfield(opts,'steps')
        if isscalar(opts.steps)
            steps(:) = opts.steps;
        else
            st = opts.steps(:).';
            if numel(st) ~= D
                error('opts.steps must be scalar or length D.');
            end
            steps = st;
        end
    end

    % ---------------- Initialize chain ----------------
    cur = par0(:).';
    curLP = -objfun(cur); % log posterior up to additive constant

    samples = zeros(nKeep, D);
    logPost = zeros(nKeep, 1);
    keepIdx = 0;

    % joint MH bookkeeping
    accCount = zeros(1,D); % for adaptation windows
    accTotal = zeros(1,D); % total accepted (same joint move for all params)
    tryTotal = zeros(1,D); % total attempted
    nAccepted = 0; % overall number of accepted joint proposals
    % ---------------- MCMC loop ----------------
    %
    for it = 1:nIter
        % One joint random-walk MH proposal
        prop = cur;
        for j = 1:D
            prop(j) = cur(j) + steps(j)*randn;
            while prop(j) < lb(j) || prop(j) > ub(j)
                prop(j) = cur(j) + steps(j)*randn;
            end
        end

        % one joint attempt for all parameters
        tryTotal = tryTotal + 1;

        propLP = -objfun(prop);
        if log(rand) < (propLP - curLP)
            cur = prop;
            curLP = propLP;

            accCount = accCount + 1;
            accTotal = accTotal + 1;
            nAccepted = nAccepted + 1;
        end

        % adapt step sizes during burn-in only
        if it <= burnin && mod(it, opts.adaptEvery) == 0
            ar = accCount / opts.adaptEvery; % joint acceptance rate per window
            steps = steps .* exp(ar - opts.targetAccept);
            steps = min(max(steps, 1e-12), 0.5*(ub-lb));
            accCount(:) = 0;
        end

        % save samples
        if it > burnin && mod(it - burnin, thin) == 0
            keepIdx = keepIdx + 1;
            samples(keepIdx,:) = cur;
            logPost(keepIdx) = curLP;
        end

        if opts.verbose && mod(it, opts.printEvery) == 0
            fprintf('iter %d / %d, kept %d / %d, acc = %.4f\n', ...
                it, nIter, keepIdx, nKeep, nAccepted / it);
        end
    end

    % ---------------- Output summaries ----------------
    out = struct();
    out.samples = samples;
    out.logPost = logPost;

    % posterior mean = Bayes estimator under squared-error loss
    out.mean = mean(samples, 1);
    out.median = median(samples, 1);
    out.std = std(samples, 0, 1);

    out.N = N;
    out.names = [ ...
        arrayfun(@(k) sprintf('mu_%d',k), 1:N, 'UniformOutput', false), ...
        {'sig_xi','al','mu0','sig0','sig_meas'} ...
    ];

    out.global_mean = out.mean(N+1:N+5); % [sig_xi, al, mu0, sig0, sig_meas]
    out.global_std = out.std (N+1:N+5);

    out.acceptRatePerParam = accTotal ./ max(tryTotal,1);
    out.acceptRateOverall = nAccepted / nIter;
    out.finalSteps = steps;

    out.lb = lb;
    out.ub = ub;
    out.par0 = par0;
    out.opts = opts;
end
%}