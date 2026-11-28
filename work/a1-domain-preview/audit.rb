# Count explicit upstream randomization switches, with one row per task config.
require 'yaml'
require 'json'
repo = File.expand_path('../..', __dir__)
groups = %w[art basic pick_and_place long_horizon]
arenas = {}
rows = []
groups.each do |group|
  Dir[File.join(repo, 'workflows/simbox/core/configs/tasks', group, '**/*.yaml')].sort.each do |file|
    YAML.load_file(file).fetch('tasks').each do |task|
      arena = task.fetch('arena_file')
      found = File.file?(File.join(repo, arena))
      arenas[arena] ||= found ? YAML.load_file(File.join(repo, arena)).fetch('fixtures') : []
      fixture_names = arenas[arena].select { |f| f.dig('texture', 'apply_randomization') == true }.map { |f| f.fetch('name') }
      cameras = Array(task['cameras']).select { |c| c['apply_randomization'] == true }.map { |c| c.fetch('name') }
      rows << {
        group: group, file: file.delete_prefix(repo + '/'), arena: arena, arena_found: found,
        table: found ? fixture_names.include?('table') : nil, floor: found ? fixture_names.include?('floor') : nil,
        wall: found ? fixture_names.any? { |name| name.start_with?('background') } : nil,
        hdr: task.dig('env_map','apply_randomization') == true, cameras: cameras
      }
    end
  end
end
puts JSON.pretty_generate(rows)
