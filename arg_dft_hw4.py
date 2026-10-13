import argparse
import numpy as np
import matplotlib.pyplot as plt
import astropy

def main():
    parser = argparse.ArgumentParser(description = 'Performs a discrete fourier transform on a given epoch of observations for the light curve labled tic0004254645 and plots the power spectrum for that range of time. Can also: 1.Show the full light curve. 2. Show the zoomed in light curve. 3. Perform the inverse dft and compare the results to the original data using chi_square 4. Perform linear interpolation of the data and plot the new power spectrum over the non-interpolated one. 5. Show how many coefficients of the transform care needed to capture a proportion of the total energy of the signal. 6. Displays a link to the TESS EB catalog so you can download your own light curve and replicate this process with it. ')
    parser.add_argument("--show_power_spectrum", type=bool,default=False,help="If True, the power spectrum of tic0004254645 will be displayed for the truncated range. If False, no plot is displayed (Default) .")
    parser.add_argument("--show_plot_unzoomed", type=bool,default=False,help="If True, a plot will be displayed of the whole light curve for tic0004254645. If False, no plot is  displayed (Default).")
    parser.add_argument("--show_plot_zoom", type=bool,default=False,help="If True, a plot will be displayed of the light curve for tic0004254645 in the truncated range. If False, no plot is  displayed (Default).")
    parser.add_argument("--inverse", type=bool,default=False,help="If True, the inverse fourier transform will be performed on the data, a plot of the result will be displayed, and the the original data is compared to the inverse dft result with the reduced chi-squared. If False, none of that is displayed.")
    parser.add_argument("--interpolate", type=bool,default=False,help="If True, linear interpolation will be performed to fill in the missing data of the truncated epoch. Three plots will then be displayed: the original light curve, the light curve with linear interpolation, and the power spectrum with interpolation plotted over the original power spectrum. ")
    parser.add_argument("--threshold", type=float,help="Gives the number of coefficients you need to keep to capture a given ratio of the total energy of the original signal. Input must range from 0-1. ")
    parser.add_argument("--show_curves", type=bool,default=False,help="If True, displays a link to the TESS EB catalog. If False, no link is displayed (Default).")
    args = parser.parse_args()
    filename = 'tic0004254645.fits'
    from astropy.io import fits
    hdul = fits.open(filename)
    times = hdul[1].data['times']
    fluxes = hdul[1].data['fluxes']
    ferrs = hdul[1].data['ferrs']
    if args.show_plot_unzoomed:
        plt.figure(figsize=(12,5))
        plt.scatter(times,fluxes,s=2)
        plt.xlabel('Time (Barycentric Julian Date )') 
        plt.ylabel('Flux') 
        plt.title('TIC 0004254645')
        plt.show()
    if args.show_plot_zoom:
        #Let's zoom in to the dates of less than 1500
        plt.figure(figsize=(12,5))
        plt.scatter(times,fluxes,s=1.9)
        plt.xlabel('Time (Barycentric Julian Date)') 
        plt.ylabel('Flux') 
        plt.title('TIC 0004254645')
        plt.xlim(1468,1475)
        plt.show()
    #make new arrays of fluxes and times in the zoomed in range
    limit = (times<=1475.1)
    truncated_time = times[limit]
    truncated_flux = fluxes[limit]      
    from numpy import zeros
    from cmath import exp,pi
    def dft(y):
        N = len(y)
        c = zeros(N//2+1, complex)
        for k in range(N//2+1):
            for n in range(N):
                c[k] += y[n]*exp(-2j*pi*k*n/N)
        return c  
    c_sub_k = dft(truncated_flux)
    c_sub_k_new = np.delete(c_sub_k,0) # remove the k=0 element
    c_sub_k_square = abs(c_sub_k_new)**2  
    k = np.arange(len(c_sub_k_new))
    if args.show_power_spectrum:
        plt.figure(figsize=(10,5))
        plt.ylabel('$|c|^2$')
        plt.xlabel('k')
        plt.title('TIC 0004254645 Power Spectrum')
        plt.plot(k,c_sub_k_square)
        plt.show()
    if args.inverse:
        N = len(truncated_flux)
        N_real = len(c_sub_k)
        c_inverse = np.zeros(N, dtype='complex')
        c_inverse[:N_real] = c_sub_k
        c_inverse[N_real:] = np.conj(c_sub_k[1:N_real-1][::-1])
        def inverse_dft(c_inverse, N):
            y = np.zeros(N, dtype='complex')
            for k in range(N):
                for n in range(N):
                    y[n] += c_inverse[k] * np.exp(2j * np.pi * k * n / N)
            return (y / N).real
    
        inverse_flux_truncated = inverse_dft(c_inverse, N)
        resid = (truncated_flux-inverse_flux_truncated) / np.std(truncated_flux)
        chisq = np.dot(resid, resid)
        reduced_chi = (chisq/(len(truncated_flux)-1))
        print("The reduced chi-squared is" + " "+ str(reduced_chi))
        plt.figure(figsize=(14, 5))
        plt.scatter(truncated_time, inverse_flux_truncated,s=1.9)
        plt.xlabel('Time (BJD)')
        plt.ylabel('Flux')
        plt.title('TIC 0004254645 Inverse Transform')
        plt.grid(True, alpha=0.3)
        plt.show()

    if args.interpolate:
        from scipy.interpolate import interp1d
        dt = np.diff(truncated_time)
        median_dt = np.median(dt)
        times_uniform = np.arange(truncated_time[0], truncated_time[-1], median_dt)
        f_interp = interp1d(truncated_time, truncated_flux, kind='linear', fill_value='extrapolate')
        fluxes_uniform = f_interp(times_uniform)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        ax1.scatter(truncated_time, truncated_flux, s=2, alpha=0.6)
        ax1.set_ylabel('Flux')
        ax1.set_title('Original 0004254645 Data')
        ax1.grid(True)
        ax2.scatter(truncated_time, truncated_flux, s=2, alpha=0.6, label='Original 0004254645 Data ')
        ax2.plot(times_uniform, fluxes_uniform, 'r-', linewidth=0.5, label='Linearly Interpolated')
        ax2.set_xlabel('Time (Barycentric Julian Date)')
        ax2.set_ylabel('Flux')
        ax2.set_title('TIC 0004254645 With Linear Interpolation')
        ax2.legend()
        ax2.grid(True)
        plt.tight_layout()
        c_sub_k_uni = dft(fluxes_uniform)
        c_sub_k_uni_new = np.delete(c_sub_k_uni,0)
        c_sub_k_square_uni = abs(c_sub_k_uni_new)**2  
        k_uni = np.arange(len(c_sub_k_uni_new))
        plt.figure(figsize=(10,5))
        plt.ylabel('$|c|^2$')
        plt.xlabel('k')
        plt.title('TIC 0004254645 Power Spectrum With Linear Interpolation')
        plt.plot(k_uni,c_sub_k_square_uni,label='With Linear Interpolation',c='blue')
        plt.plot(k,c_sub_k_square,label='Without Linear Interpolation',c='orange')
        plt.legend()
        plt.show()
    if args.threshold:
        def keep_coefficients(ck_squared,energy_threshold):
            
            #Calculate the energy contribution of each coefficient
            total_energy = np.sum(ck_squared)
            
            #Sort coefficients by energy in descending order
            sorted_indices = np.argsort(ck_squared)[::-1]
            sorted_energies = ck_squared[sorted_indices]
            
            #Calculate cumulative energy fraction
            cumulative_energy_fraction = np.cumsum(sorted_energies) / total_energy
            
            #Determine how many coefficients must be kept to meet the threshold
            coeffs_to_keep = np.searchsorted(cumulative_energy_fraction, energy_threshold)
            if energy_threshold >=0 and energy_threshold <=1:
                return(coeffs_to_keep)
            else:
                raise ValueError("Threshold must be a number between 0 and 1 inclusive.")        
        print("You must keep at least" + " " + str(keep_coefficients(c_sub_k_square,args.threshold)) + " " + "coefficients to capture " + str(args.threshold*100) + "%" + " " + "of the energy." )
    if args.show_curves:
        def print_hyperlink(url, text):
            print(f"{url} {text}")

        print_hyperlink("https://tessebs.villanova.edu", "Click here to access light curves.")


if __name__ == "__main__":
    main()