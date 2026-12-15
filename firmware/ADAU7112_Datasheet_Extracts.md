# ADAU7112 Datasheet Extracts
THEORY OF OPERATION
The ADAU7112 provides up to two channels of decimation
from a 1-bit PDM source to a 24-bit PCM audio output. The
downsampling ratio is 64 × fS, with fS being the PCM output
sampling rate. All channels decimate at the same ratio. The 24-bit
downsampled PCM audio is output via standard I2S or TDM
format.
The input sources for the ADAU7112 can be any device that has
a slave PDM output, such as a digital microphone. The output
pins of these microphones can connect directly to the input pins
of the ADAU7112.
The PDM_DAT input pin is connected to the data output of the
PDM sources. Internally, there are two channels, Channel 0 and
Channel 1. The mapping of the PDM_DAT input data to
internal channels is shown in Table 7.

POWER-UP AND INITIALIZATION
The ADAU7112 requires two power supplies to function: IOVDD
and the DVDD. Both power supplies can be applied at the same
time. If the power supplies are applied at different times, IOVDD
must be applied first and then DVDD can be applied at any
point after. There are no timing restrictions.
After the power supplies stabilize, the device initializes and is
ready to accept incoming I2S clocks.
After the initialization is complete and I2S clocks are applied, it
takes 16 full frame synchronization cycles to begin sending out
PDM clocks. When the PDM clocks start, and after another 48
frame synchronization cycles, the PDM data is available on the
SDATA pin. These 64 frame sync cycles are listed in Table 1.
CLOCKING
After power is applied and the power-up initialization is complete,
the device is ready to accept I2S clocks. At this point, it takes 16
full frame synchronization cycles for the device to fully initialize
and start sending PDM clocks. If during normal operation the
bit clock or frame synchronization is removed, the ADAU7112
PDM_CLK outputs stop immediately and the ADAU7112
automatically enters a low power state. See the Power-Down State
section for more details. When the clocks resume, the ADAU7112
relocks to the bit clock and the frame synchronization signals and
adjusts the PDM_CLK outputs accordingly. The length of time
before the PDM clock outputs resume is 4 frames ± 1 frame to
lock to the incoming signal. If the format of the clock signals
changes, the ADAU7112 detects this change at the end of the
frame and stops the PDM clock outputs. Then, the device
reconfigures and resumes sending PDM clocks with no user
intervention. Again, this usually takes 4 frames ± 1 frame to
lock to the incoming signal.
The ADAU7112 requires a BCLK rate that is a minimum of 64×
the frame sync (FSYNC) sample rate. BCLK rates of 128×, 192×,
256×, 384×, and 512× the FSYNC rate are also supported. The
ADAU7112 automatically detects the ratio between BCLK and
FSYNC and generates a PDM clock output at 64× the FSYNC
rate. The minimum sampling rate is 4 kHz, and the maximum
sample rate is 96 kHz. The PDM clock range is 256 kHz to
6.144 MHz. Internally, all processing is performed at the
PDM_CLK rate.
POWER-DOWN STATE
The ADAU7112 can be placed in a power-down state by
stopping the frame and bit clocks that are being sent to the device.
To exit power-down mode, resume sending frame and bit clocks
to the device.
SERIAL AUDIO OUTPUT INTERFACE
The ADAU7112 supports I2S and TDM serial output formats.
Up to TDM-16 can be used, but the ADAU7112 can only place
data in the first eight slots. The internal channel pair can be
routed to one of four different pairs of output slots using the
CONFIG pin.
Table 9 lists the available settings using the CONFIG pin. For
the I2S configuration, the two internal channels are placed in
the audio stream as shown in Figure 11.
For the TDM format, the configuration is independent of the
actual number of TDM slots available. The configuration
determines the slots in which the data is placed. However, if the
bit clock to frame clock ratio is such that the slot can never be
reached, the data is lost.
For example, if the CONFIG pin is pulled up through a 47 kΩ
resistor to IOVDD, the data is placed in Slot 5 and Slot 6. Then,
if the bit clock being sent is 128 × fS, there are only four slots in
each frame. Slot 5 and Slot 6 are never reached.
See Table 8 for supported bit clock to frame clock ratios and the
resulting number of TDM data slots. Figure 14 through Figure 17
show the different options for placing the data in Slot 1 to Slot 8.
These options also apply to any of the supported bit clock to
frame clock ratios.
For the TDM-12 and TDM-16 clock rates, the data can only be
placed in Slot 1 to Slot 8.
The SDATA pin is in tristate high impedance mode, except
when the port is driving serial data.
With the CONFIG pin tied to IOVDD, the serial port is in I2S
stereo mode with a 50/50 duty cycle frame clock expected. In
this mode, the frame starts with the falling edge of the frame
synchronization, and the expected duty cycle is 50% high and
50% low. Channel 0 sends out data when the clock is low, and as
soon as the frame synchronization goes high, the data from
Channel 0 is stopped and Channel 1 begins sending data. Both
edges of the frame synchronization clock are used. If the duty
cycle is not 50/50, there may be errors in the resulting data. In
this mode, there must be 64 bit clock cycles per frame.
The ADAU7112 can support six different bit clock rates of 64×,
128×, 192×, 256×, 384×, or 512× the output sample rate. These
bit clock rates result in five different TDM formats that are
supported. A ratio of 64 × fS changes the ADAU7112 to I2S
mode. See Table 8 for details.
In TDM mode, the frame synchronization is expected to be a
positive going pulse that is at least one bit clock period wide.
The falling edge is not important and is not considered as long
as it is low long enough to meet the timing specification to be
read as a low before going back high. The frame starts with the
rising edge of this pulse.
