//! # Image Signal Processor (ISP)
//!
//! ## Overview
//!
//! The ISP turns the raw pictures of a camera sensor into color while they arrive from
//! [MIPI-CSI](crate::mipi_csi), without the CPU. In the order of the hardware, it subtracts the
//! black level, applies the white balance, interpolates the missing colors of each pixel
//! (demosaic), applies a color matrix and a gamma curve, and converts the result to the output
//! format.
//!
//! It also measures each picture: how bright its parts are, and the color of the pixels that may
//! be grey. Use this to set the exposure of the sensor and the white balance.
//!
//! ## Usage
//!
//! Create an [`Isp`], and give the MIPI-CSI driver the same
//! [output format](crate::mipi_csi::CapturePixelFormat). Do not use a raw format of the MIPI-CSI
//! driver while an [`Isp`] exists: these switch the processing off.
//!
//! New settings take effect together at the start of the next picture.
//!
//! ## Limitations
//!
//! - The picture comes from MIPI-CSI as RAW10. Other inputs are not implemented.
//! - No lens shading, dead pixel, noise or sharpness correction, no histogram and no autofocus
//!   measurement.

use crate::{
    pac::isp::RegisterBlock,
    peripherals::{HP_SYS_CLKRST, ISP},
    system::{GenericPeripheralGuard, Peripheral},
};

/// The widest picture that the ISP processes.
pub const MAX_WIDTH: u16 = 1920;
/// The highest picture that the ISP processes.
pub const MAX_HEIGHT: u16 = 1280;

/// The colors of the upper left four pixels of the sensor, row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum BayerOrder {
    /// Blue, green, green, red.
    Bggr = 0,
    /// Green, blue, red, green.
    Gbrg = 1,
    /// Green, red, blue, green.
    Grbg = 2,
    /// Red, green, green, blue.
    Rggb = 3,
}

/// The format of the processed picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum OutputFormat {
    /// YCbCr 4:2:2, BT.601 with the full range. Two bytes per pixel.
    Yuv422 = 1,
    /// RGB565. Two bytes per pixel.
    Rgb565 = 4,
}

/// Configuration of the ISP.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Width of the picture in pixels, at most [`MAX_WIDTH`].
    pub width: u16,
    /// Height of the picture in pixels, at most [`MAX_HEIGHT`].
    pub height: u16,
    /// The arrangement of the colors on the sensor.
    pub bayer_order: BayerOrder,
    /// The format of the processed picture.
    pub output_format: OutputFormat,
    /// What the sensor sends for black, on a scale up to 255.
    pub black_level: u8,
    /// The gamma curve in 16 segments, from dark to bright. Each one is the binary logarithm of
    /// its width, and the output at its end. The widths add up to 256.
    pub gamma: [(u8, u8); 16],
    /// Which pixels may be grey.
    pub grey: GreyRange,
}

/// Which pixels count as grey in [`Statistics`]. The ratios are in 1/256, before the white
/// balance.
#[derive(Clone, Copy, Debug)]
pub struct GreyRange {
    /// The lowest and highest sum of red, green and blue, up to 1023.
    pub luminance: (u16, u16),
    /// The lowest and highest ratio of red to green, up to 1023.
    pub red: (u16, u16),
    /// The lowest and highest ratio of blue to green, up to 1023.
    pub blue: (u16, u16),
}

/// What the ISP measured in a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Statistics {
    /// The mean brightness of 5x5 equal parts of the picture, row by row. Before the gamma curve.
    pub brightness: [u8; 25],
    /// How many pixels are in the [`GreyRange`].
    pub grey_pixels: u32,
    /// The sums of red, green and blue of these pixels.
    pub grey_sums: [u32; 3],
}

/// The configuration is not valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum ConfigError {
    /// The picture is empty or larger than [`MAX_WIDTH`] and [`MAX_HEIGHT`].
    InvalidSize,
    /// The widths of the gamma curve do not add up to 256, or one is above 128.
    InvalidGamma,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidSize => write!(f, "the picture is empty or larger than 1920x1280"),
            Self::InvalidGamma => write!(f, "the widths of the gamma curve are not valid"),
        }
    }
}

impl core::error::Error for ConfigError {}

/// The running image signal processor.
pub struct Isp<'d> {
    isp: ISP<'d>,
    // The registers are clocked by the CSI host.
    _csi_guard: GenericPeripheralGuard<{ Peripheral::MipiCsi as u8 }>,
}

impl<'d> Isp<'d> {
    /// Starts to process the pictures that arrive from MIPI-CSI.
    ///
    /// White balance and colors stay as the sensor sees them until
    /// [`Self::set_colors`] is called.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if the hardware does not support the configuration.
    pub fn new(isp: ISP<'d>, config: Config) -> Result<Self, ConfigError> {
        if !(1..=MAX_WIDTH).contains(&config.width) || !(1..=MAX_HEIGHT).contains(&config.height) {
            return Err(ConfigError::InvalidSize);
        }
        if config.gamma.iter().any(|&(width, _)| width > 7)
            || config
                .gamma
                .iter()
                .map(|&(width, _)| 1 << width)
                .sum::<u32>()
                != 256
        {
            return Err(ConfigError::InvalidGamma);
        }

        let mut this = Self {
            isp,
            _csi_guard: GenericPeripheralGuard::new(),
        };
        // The fastest clock. The ISP takes one pixel per cycle, and its input overflows if the
        // sensor sends them faster.
        enable_clock(1);
        this.configure(&config);
        this.set_colors([256; 3], [[256, 0, 0], [0, 256, 0], [0, 0, 256]]);
        this.regs().cntl().modify(|_, w| w.isp_en().set_bit());
        Ok(this)
    }

    /// Sets the gains of red, green and blue, and the color matrix. All are in 1/256.
    ///
    /// Each row of the matrix makes one color of the output from red, green and blue. Gains are
    /// limited to 4095, and coefficients to -4095 to 4095.
    pub fn set_colors(&mut self, gains: [u16; 3], matrix: [[i16; 3]; 3]) {
        let isp = self.regs();
        let [r, g, b] = gains.map(|gain| gain.min(0xfff));
        let [red, green, blue] = matrix.map(|row| {
            // 12 bits and the sign.
            row.map(|value| value.unsigned_abs().min(0xfff) | u16::from(value < 0) << 12)
        });
        isp.wbg_coef_r().write(|w| unsafe { w.wbg_r().bits(r) });
        isp.wbg_coef_g().write(|w| unsafe { w.wbg_g().bits(g) });
        isp.wbg_coef_b().write(|w| unsafe { w.wbg_b().bits(b) });
        isp.ccm_coef0()
            .write(|w| unsafe { w.ccm_rr().bits(red[0]).ccm_rg().bits(red[1]) });
        isp.ccm_coef1()
            .write(|w| unsafe { w.ccm_rb().bits(red[2]).ccm_gr().bits(green[0]) });
        isp.ccm_coef3()
            .write(|w| unsafe { w.ccm_gg().bits(green[1]).ccm_gb().bits(green[2]) });
        isp.ccm_coef4()
            .write(|w| unsafe { w.ccm_br().bits(blue[0]).ccm_bg().bits(blue[1]) });
        isp.ccm_coef5()
            .write(|w| unsafe { w.ccm_bb().bits(blue[2]) });
        isp.shadow_reg_ctrl()
            .modify(|_, w| w.wbg_update().set_bit().ccm_update().set_bit());
    }

    /// Measures the next picture that starts.
    ///
    /// [`Self::statistics`] returns the result once that picture is over, so after up to two
    /// picture periods.
    pub fn measure(&mut self) {
        let isp = self.regs();
        isp.ae_ctrl().modify(|_, w| w.ae_update().set_bit());
        // The sums only restart when the measurement does.
        isp.cntl().modify(|_, w| w.awb_en().clear_bit());
        isp.cntl().modify(|_, w| w.awb_en().set_bit());
    }

    /// Returns the result of the last [`Self::measure`].
    pub fn statistics(&self) -> Statistics {
        let isp = self.regs();
        let brightness = [
            isp.ae_block_mean_0().read().bits(),
            isp.ae_block_mean_1().read().bits(),
            isp.ae_block_mean_2().read().bits(),
            isp.ae_block_mean_3().read().bits(),
            isp.ae_block_mean_4().read().bits(),
            isp.ae_block_mean_5().read().bits(),
            isp.ae_block_mean_6().read().bits(),
        ];
        Statistics {
            brightness: core::array::from_fn(|i| brightness[i / 4].to_be_bytes()[i % 4]),
            grey_pixels: isp.awb0_white_cnt().read().bits(),
            grey_sums: [
                isp.awb0_acc_r().read().bits(),
                isp.awb0_acc_g().read().bits(),
                isp.awb0_acc_b().read().bits(),
            ],
        }
    }

    fn configure(&mut self, config: &Config) {
        let isp = self.regs();
        let Config { width, height, .. } = *config;

        // The reset values enable stages and expect packets for the start and the end of a line,
        // so everything is written from zero.
        isp.clk_en()
            .write(|w| unsafe { w.bits(0) }.clk_en().set_bit());
        isp.cntl().write(|w| unsafe { w.bits(0) });
        isp.int_ena().write(|w| unsafe { w.bits(0) });
        isp.frame_cfg().write(|w| unsafe {
            w.bits(0);
            w.hadr_num().bits(width - 1);
            w.vadr_num().bits(height - 1);
            w.bayer_mode().bits(config.bayer_order as u8)
        });
        // BT.601 with the full range.
        isp.yuv_format()
            .write(|w| w.yuv_mode().clear_bit().yuv_range().clear_bit());
        // Settings take effect at the start of the picture after their update bit is set.
        isp.shadow_reg_ctrl()
            .modify(|_, w| unsafe { w.shadow_update_sel().bits(2) });

        isp.blc_value().write(|w| unsafe {
            w.blc_r0_value().bits(config.black_level);
            w.blc_r1_value().bits(config.black_level);
            w.blc_r2_value().bits(config.black_level);
            w.blc_r3_value().bits(config.black_level)
        });
        // Without the stretch, white would become darker by the black level.
        isp.blc_ctrl0().write(|w| {
            w.blc_r0_stretch().set_bit();
            w.blc_r1_stretch().set_bit();
            w.blc_r2_stretch().set_bit();
            w.blc_r3_stretch().set_bit()
        });
        isp.shadow_reg_ctrl()
            .modify(|_, w| w.blc_update().set_bit());

        // Three bits for each width and eight for each output, the first segment highest.
        let mut widths = [0; 2];
        let mut outputs = [0; 4];
        for (i, &(width, output)) in config.gamma.iter().enumerate() {
            widths[i / 8] = widths[i / 8] << 3 | u32::from(width);
            outputs[i / 4] = outputs[i / 4] << 8 | u32::from(output);
        }
        let [x1, x2] = widths;
        let [y1, y2, y3, y4] = outputs;
        unsafe {
            isp.gamma_rx1().write(|w| w.bits(x1));
            isp.gamma_rx2().write(|w| w.bits(x2));
            isp.gamma_ry1().write(|w| w.bits(y1));
            isp.gamma_ry2().write(|w| w.bits(y2));
            isp.gamma_ry3().write(|w| w.bits(y3));
            isp.gamma_ry4().write(|w| w.bits(y4));
            isp.gamma_gx1().write(|w| w.bits(x1));
            isp.gamma_gx2().write(|w| w.bits(x2));
            isp.gamma_gy1().write(|w| w.bits(y1));
            isp.gamma_gy2().write(|w| w.bits(y2));
            isp.gamma_gy3().write(|w| w.bits(y3));
            isp.gamma_gy4().write(|w| w.bits(y4));
            isp.gamma_bx1().write(|w| w.bits(x1));
            isp.gamma_bx2().write(|w| w.bits(x2));
            isp.gamma_by1().write(|w| w.bits(y1));
            isp.gamma_by2().write(|w| w.bits(y2));
            isp.gamma_by3().write(|w| w.bits(y3));
            isp.gamma_by4().write(|w| w.bits(y4));
        }
        isp.gamma_ctrl().modify(|_, w| w.gamma_update().set_bit());

        let (part_width, part_height) = (width / 5, height / 5);
        let part_pixels = u32::from(part_width) * u32::from(part_height);
        isp.ae_bx()
            .write(|w| unsafe { w.ae_x_start().bits(0).ae_x_bsize().bits(part_width) });
        isp.ae_by()
            .write(|w| unsafe { w.ae_y_start().bits(0).ae_y_bsize().bits(part_height) });
        unsafe {
            isp.ae_winpixnum().write(|w| w.bits(part_pixels));
            // The hardware multiplies by this instead of dividing.
            isp.ae_win_reciprocal()
                .write(|w| w.bits((1 << 20) / part_pixels.max(1)));
        }
        // After the demosaic, before the gamma curve.
        isp.ae_ctrl().modify(|_, w| w.ae_select().clear_bit());

        // Before the color matrix.
        isp.awb_mode()
            .write(|w| unsafe { w.awb_mode().bits(1).awb_sample().clear_bit() });
        isp.awb_hscale()
            .write(|w| unsafe { w.awb_lpoint().bits(0).awb_rpoint().bits(width - 1) });
        isp.awb_vscale()
            .write(|w| unsafe { w.awb_tpoint().bits(0).awb_bpoint().bits(height - 1) });
        let GreyRange {
            luminance,
            red,
            blue,
        } = config.grey;
        isp.awb_th_lum().write(|w| unsafe {
            w.awb_min_lum().bits(luminance.0.min(0x3ff));
            w.awb_max_lum().bits(luminance.1.min(0x3ff))
        });
        isp.awb_th_rg().write(|w| unsafe {
            w.awb_min_rg().bits(red.0.min(0x3ff));
            w.awb_max_rg().bits(red.1.min(0x3ff))
        });
        isp.awb_th_bg().write(|w| unsafe {
            w.awb_min_bg().bits(blue.0.min(0x3ff));
            w.awb_max_bg().bits(blue.1.min(0x3ff))
        });

        isp.cntl().write(|w| unsafe {
            w.bits(0);
            w.mipi_data_en().set_bit();
            // The picture comes from the CSI host.
            w.isp_in_src().bits(0);
            // RAW10.
            w.isp_data_type().bits(1);
            w.isp_out_type().bits(config.output_format as u8);
            w.blc_en().set_bit();
            w.wbg_en().set_bit();
            w.demosaic_en().set_bit();
            w.ccm_en().set_bit();
            w.gamma_en().set_bit();
            w.rgb2yuv_en().set_bit();
            w.yuv2rgb_en()
                .bit(config.output_format == OutputFormat::Rgb565);
            w.ae_en().set_bit();
            w.awb_en().set_bit()
        });
    }

    fn regs(&self) -> &RegisterBlock {
        self.isp.register_block()
    }
}

impl Drop for Isp<'_> {
    fn drop(&mut self) {
        disable();
    }
}

/// Resets the ISP and clocks it with 240 MHz divided by `divider`.
pub(crate) fn enable_clock(divider: u8) {
    let clocks = HP_SYS_CLKRST::regs();
    clocks.peri_clk_ctrl25().modify(|_, w| unsafe {
        // PLL_F240M.
        w.isp_clk_src_sel().bits(1);
        w.isp_clk_en().set_bit()
    });
    clocks
        .peri_clk_ctrl26()
        .modify(|_, w| unsafe { w.isp_clk_div_num().bits(divider - 1) });
    clocks.hp_rst_en0().modify(|_, w| w.rst_en_isp().set_bit());
    clocks
        .hp_rst_en0()
        .modify(|_, w| w.rst_en_isp().clear_bit());
}

pub(crate) fn disable() {
    let isp = ISP::regs();
    isp.cntl().write(|w| unsafe { w.bits(0) });
    isp.clk_en().write(|w| w.clk_en().clear_bit());
    HP_SYS_CLKRST::regs()
        .peri_clk_ctrl25()
        .modify(|_, w| w.isp_clk_en().clear_bit());
}
