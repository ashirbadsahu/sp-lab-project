%% SP Project Part 1: Non-ideal Sampling
clc; clear; close all;

% Signal definition
Fs = 1000;              % Sampling frequency (Hz)
Ts = 1/Fs;
T_end = 1;
t_ideal = 0:Ts:T_end;
L = length(t_ideal);

sig1 = @(t) sin(2*pi*10*t);
sig2 = @(t) 0.5*cos(2*pi*15*t) + 0.3*sin(2*pi*40*t);
sig3 = @(t) sinc(10*(t - 0.5));

signals = {sig1, sig2, sig3};
sig_names = {'10Hz Sine', 'Multi-tone', 'Sinc Pulse'};

% Scenario A: jittered sampling (t = nTs + kn*Delta)
fprintf('--- Running Scenario A: Jittered Sampling ---\n');
Delta = Ts/10;
K_values = 1:4;
MSE_results_A = zeros(length(K_values), 3);

figure('Name', 'Scenario A: Reconstruction Examples');

for s_idx = 1:3
    current_sig = signals{s_idx};
    x_ideal = current_sig(t_ideal);

    subplot(3, 1, s_idx);
    plot(t_ideal, x_ideal, 'k', 'LineWidth', 1.5); hold on;
    title(['Original Signal: ' sig_names{s_idx}]);
    xlabel('Time (s)'); ylabel('Amplitude');

    for k_idx = 1:length(K_values)
        K = K_values(k_idx);
        kn = randi([-K, K], 1, L);
        t_jitter = t_ideal + (kn * Delta);
        x_hat = current_sig(t_jitter);

        % Cubic spline interpolation to ideal grid
        x_rec = interp1(t_jitter, x_hat, t_ideal, 'spline');

        err = x_ideal - x_rec;
        MSE_results_A(k_idx, s_idx) = mean(err.^2);

        if K == 4
            scatter(t_jitter(1:10:end), x_hat(1:10:end), 20, 'r', 'filled');
            plot(t_ideal, x_rec, 'g--', 'LineWidth', 1);
        end
    end
    legend('Ideal', 'Jittered Samples (K=4)', 'Reconstructed (K=4)');
end

figure('Name', 'Scenario A Performance');
plot(K_values, MSE_results_A, '-o', 'LineWidth', 2);
grid on;
title('Reconstruction Error vs Jitter Magnitude (K)');
xlabel('K (Max Deviation Integer)'); ylabel('Mean Squared Error (MSE)');
legend(sig_names);

% Scenario B: missing samples
fprintf('\n--- Running Scenario B: Missing Samples ---\n');
p_range = 0.01:0.01:0.1;
MSE_results_B = zeros(length(p_range), 3);

figure('Name', 'Scenario B: Reconstruction Examples');

for s_idx = 1:3
    current_sig = signals{s_idx};
    x_ideal = current_sig(t_ideal);

    subplot(3, 1, s_idx);
    plot(t_ideal, x_ideal, 'k', 'LineWidth', 1.5); hold on;
    title(['Original Signal: ' sig_names{s_idx}]);

    num_trials = 50;

    for p_idx = 1:length(p_range)
        p = p_range(p_idx);
        trial_errors = zeros(1, num_trials);

        for tr = 1:num_trials
            mask = rand(1, L) > p;
            if sum(mask) < 2
                mask(1) = 1; mask(end) = 1;
            end
            t_avail = t_ideal(mask);
            x_tilde = x_ideal(mask);

            % Cubic spline interpolation over missing samples
            x_rec = interp1(t_avail, x_tilde, t_ideal, 'spline');

            err = x_ideal - x_rec;
            trial_errors(tr) = mean(err.^2);

            if p_idx == length(p_range) && tr == 1
                scatter(t_avail(1:10:end), x_tilde(1:10:end), 10, 'b', 'filled');
                plot(t_ideal, x_rec, 'm--', 'LineWidth', 1);
            end
        end
        MSE_results_B(p_idx, s_idx) = mean(trial_errors);
    end
    legend('Ideal', 'Available Samples (p=0.1)', 'Reconstructed');
end

figure('Name', 'Scenario B Performance');
plot(p_range, MSE_results_B, '-o', 'LineWidth', 2);
grid on;
title('Reconstruction Error vs Drop Probability (p)');
xlabel('Probability of Missing Sample (p)'); ylabel('Mean Squared Error (MSE)');
legend(sig_names);