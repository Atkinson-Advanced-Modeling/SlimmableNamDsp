// Demonstration  using the adjustable-size WaveNet.

#include <iostream>
#include <cmath>
#include <filesystem>
#include <vector>
#include <string>
#include <cstring>

#define M_PI 3.14159265358979323846

// Config class
class Config
{
  // [--help] [-i <input_file>] [-o <output_dir>]
public:
  Config(int argc, char** argv)
  {
    program_name = argv[0];
    // Parse the arguments
    for (int i = 1; i < argc; i++)
    {
      if (strcmp(argv[i], "--help") == 0)
      {
        help = true;
      }
      else if (strcmp(argv[i], "-i") == 0)
      {
        if (i + 1 < argc)
        {
          input_file = argv[i + 1];
        }
      }
      else if (strcmp(argv[i], "-o") == 0)
      {
        if (i + 1 < argc)
        {
          output_dir = argv[i + 1];
        }
      }
    }
  }
  ~Config() = default;

  bool valid() const
  {
    // If help was requested, we're valid
    if (help)
    {
      return true;
    }

    // If an input file was provided, it must exist
    if (!input_file.empty() && !std::filesystem::exists(input_file))
    {
      return false;
    }

    // If an output directory was provided, it must exist
    if (!output_dir.empty() && !std::filesystem::exists(output_dir))
    {
      return false;
    }

    // If we got here, we're valid
    return true;
  }
  void print_help() const
  {
    std::cout << "Usage: " << program_name << " [--help] [-i <input_file>] [-o <output_dir>]" << std::endl;
  }

  bool help = false;
  std::string input_file;
  std::string output_dir;

private:
  std::string program_name;
};

std::vector<float> generate_test_signal(const int sample_rate)
{
  // Create a three-second sine wave at 440 Hz.
  const int num_seconds = 3;
  const int num_samples = sample_rate * num_seconds;
  const float frequency = 440.0;
  const float amplitude = 0.5;

  std::vector<float> signal(num_samples);
  for (int i = 0; i < num_samples; i++)
  {
    signal[i] = amplitude * sin(2 * M_PI * frequency * i / static_cast<float>(sample_rate));
  }
  return signal;
}

int main(int argc, char** argv)
{
  auto config = Config(argc, argv);

  if (!config.valid() || config.help)
  {
    config.print_help();
    return config.valid() ? 0 : 1;
  }

  // Load the model from a file
  model = get_dsp(config.input_file);

  const int sample_rate = static_cast<int>(model.GetExpectedSampleRate());

  // Find out about the special settings the model has
  auto special_settings = model.GetSpecialSettings();


  // Get a test signal ready
  auto test_signal = generate_test_signal(sample_rate);

  // For each of the sizes that the model says it can be adjusted to, run a test signal through it and write the
  // output as a WAVE file.
  for (auto size : model.get_adjustable_sizes())
  {
    // Set the size of the model
    model.adjust_size(size);

    // Run a test signal through the model
    auto output = model.process(test_signal);

    // Write the output to a WAVE file with the size in the filename
    write_wave_file(output, "output_" + std::to_string(size) + ".wav");
  }
}